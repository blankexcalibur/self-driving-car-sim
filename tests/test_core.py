"""
Unit tests for core geometry, fitness, GA logic, and config.

Run with:  python -m pytest tests/test_core.py -v
"""

import sys
import os
import math
import json
import copy
import tempfile
import random

# Add project root to path so imports work when running from tests/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch

# ── We need pygame initialized before importing Car (it uses pygame.Surface) ──
import pygame
pygame.init()
# Create a tiny hidden display so pygame.Surface works during tests
pygame.display.set_mode((1, 1))


from car import Car
from checkpoint_utils import load_brain_checkpoint
from road import Road
from config import SimConfig
from population_utils import build_next_generation, rank_population, spawn_ai_population
from simulation_world import CurriculumWorld, VisualWorld
from traffic_light_utils import update_traffic_lights
from torch_brain import TorchBrain
from visualizer import NNVisualizer


# ============================================================================
# Geometry helpers (line intersection)
# ============================================================================

class TestLineIntersection:
    """Tests for Car._get_intersection — the core line-segment intersection."""

    def _make_car(self):
        return Car(100, 100, 30, 50, "DUMMY")

    def test_perpendicular_cross(self):
        """Two perpendicular segments that cross should return an intersection."""
        c = self._make_car()
        result = c._get_intersection((0, 5), (10, 5), (5, 0), (5, 10))
        assert result is not None
        assert abs(result["x"] - 5) < 1e-6
        assert abs(result["y"] - 5) < 1e-6

    def test_parallel_no_cross(self):
        """Two parallel segments should NOT intersect."""
        c = self._make_car()
        result = c._get_intersection((0, 0), (10, 0), (0, 1), (10, 1))
        assert result is None

    def test_non_overlapping(self):
        """Segments that would cross if extended, but don't actually overlap."""
        c = self._make_car()
        result = c._get_intersection((0, 0), (1, 0), (5, -1), (5, 1))
        assert result is None

    def test_t_intersection(self):
        """A T-shaped intersection at the endpoint of one segment."""
        c = self._make_car()
        result = c._get_intersection((0, 5), (10, 5), (5, 0), (5, 5))
        assert result is not None

    def test_collinear_no_overlap(self):
        """Collinear segments that don't overlap return None (bottom == 0)."""
        c = self._make_car()
        result = c._get_intersection((0, 0), (3, 0), (5, 0), (10, 0))
        assert result is None


# ============================================================================
# Polygon intersection
# ============================================================================

class TestPolygonIntersection:
    def _make_car(self):
        return Car(100, 100, 30, 50, "DUMMY")

    def test_overlapping_rectangles(self):
        """Two overlapping rectangles should register as intersecting."""
        c = self._make_car()
        poly1 = [(0, 0), (10, 0), (10, 10), (0, 10)]
        poly2 = [(5, 5), (15, 5), (15, 15), (5, 15)]
        assert c._polygons_intersect(poly1, poly2)

    def test_separated_rectangles(self):
        """Two clearly separated rectangles should NOT intersect."""
        c = self._make_car()
        poly1 = [(0, 0), (2, 0), (2, 2), (0, 2)]
        poly2 = [(10, 10), (12, 10), (12, 12), (10, 12)]
        assert not c._polygons_intersect(poly1, poly2)


# ============================================================================
# Car polygon creation
# ============================================================================

class TestCarPolygon:
    def test_polygon_has_four_points(self):
        c = Car(100, 100, 30, 50, "DUMMY")
        assert len(c.polygon) == 4

    def test_polygon_center_is_car_position(self):
        """Average of polygon corners should be close to (x, y)."""
        c = Car(200, 300, 30, 50, "DUMMY")
        avg_x = sum(p[0] for p in c.polygon) / 4
        avg_y = sum(p[1] for p in c.polygon) / 4
        assert abs(avg_x - 200) < 1e-3
        assert abs(avg_y - 300) < 1e-3

    def test_polygon_rotates_with_angle(self):
        c = Car(100, 100, 30, 50, "DUMMY")
        poly0 = list(c.polygon)
        c.angle = math.pi / 4
        c.polygon = c._create_polygon()
        # At least one corner should have moved
        moved = any(
            abs(poly0[i][0] - c.polygon[i][0]) > 1 or
            abs(poly0[i][1] - c.polygon[i][1]) > 1
            for i in range(4)
        )
        assert moved


# ============================================================================
# Fitness tracking
# ============================================================================

class TestFitness:
    def test_initial_fitness_is_zero(self):
        c = Car(100, 100, 30, 50, "DUMMY")
        assert c.get_fitness() == 0.0

    def test_fitness_increases_with_forward_movement(self):
        """Moving the car forward (decreasing y) should increase fitness."""
        c = Car(100, 500, 30, 50, "DUMMY")
        c.distance_traveled = 200.0
        c.frames_alive = 100
        assert c.get_fitness() > 0

    def test_distance_dominates_over_frames(self):
        """A car that traveled far should beat one that barely moved but survived longer."""
        fast = Car(100, 100, 30, 50, "DUMMY")
        fast.distance_traveled = 500
        fast.frames_alive = 50

        slow = Car(100, 100, 30, 50, "DUMMY")
        slow.distance_traveled = 15  # just above non-mover threshold
        slow.frames_alive = 300  # realistic: ~5 seconds at 60fps

        assert fast.get_fitness() > slow.get_fitness()

    def test_non_mover_gets_zero_fitness(self):
        """A car that barely moved should get 0 fitness regardless of survival time."""
        c = Car(100, 100, 30, 50, "DUMMY")
        c.distance_traveled = 5
        c.frames_alive = 999
        assert c.get_fitness() == 0.0

    def test_obstacle_dodge_bonus(self):
        """A car that dodged obstacles should score higher than one that didn't."""
        dodger = Car(100, 100, 30, 50, "DUMMY")
        dodger.distance_traveled = 200
        dodger.frames_alive = 100
        dodger.obstacles_passed = 3

        no_dodge = Car(100, 100, 30, 50, "DUMMY")
        no_dodge.distance_traveled = 200
        no_dodge.frames_alive = 100
        no_dodge.obstacles_passed = 0

        assert dodger.get_fitness() > no_dodge.get_fitness()
        # Each obstacle adds 80 to fitness (incentivizes obstacle avoidance)
        assert dodger.get_fitness() - no_dodge.get_fitness() == pytest.approx(240.0)


class TestFitnessLanePenalties:
    """Thorough tests for lane-centering, on-marking, speed, zigzag, and lane diversity."""

    def _make_car_with_metrics(self, **kw):
        """Create a car with pre-set fitness metrics for testing."""
        c = Car(100, 100, 30, 50, "DUMMY")
        c.distance_traveled = kw.get("dist", 300.0)
        c.frames_alive = kw.get("frames", 200)
        c.obstacles_passed = kw.get("obs", 0)
        c.max_speed = kw.get("max_speed", 5.0)
        # Speed tracking
        speed = kw.get("speed_ratio", 0.7)
        c._speed_sum = speed * c.max_speed * 200
        c._speed_samples = 200
        # Lane deviation
        avg_dev = kw.get("avg_dev", 10.0)
        c._lane_deviation_sum = avg_dev * 200
        c._lane_deviation_samples = 200
        # On-marking
        marking_pct = kw.get("marking_pct", 0.0)
        c._total_tracked_frames = 200
        c._on_marking_frames = int(marking_pct * 200)
        c._max_marking_streak = kw.get("max_marking_streak", 0)
        # Lanes visited
        c._lanes_visited = kw.get("lanes_visited", {0})
        # Zigzag
        c._steer_changes = kw.get("steer_changes", 0)
        # Edge riding
        c._near_edge_frames = kw.get("edge_frames", 0)
        c._max_edge_streak = kw.get("max_edge_streak", 0)
        return c

    def test_well_centered_gets_bonus(self):
        """avg_dev <= 15 → 1.20× bonus."""
        centered = self._make_car_with_metrics(avg_dev=5)
        drifting = self._make_car_with_metrics(avg_dev=25)
        assert centered.get_fitness() > drifting.get_fitness()

    def test_on_marking_devastating_penalty(self):
        """avg_dev > 60 → 0.15× — almost zero fitness."""
        on_mark = self._make_car_with_metrics(avg_dev=75)
        centered = self._make_car_with_metrics(avg_dev=10)
        assert on_mark.get_fitness() < centered.get_fitness() * 0.20

    def test_marking_penalty_range_35_to_60(self):
        """avg_dev 35–60 ramps from 1.0× down to 0.25×."""
        at_35 = self._make_car_with_metrics(avg_dev=35)
        at_60 = self._make_car_with_metrics(avg_dev=60)
        assert at_35.get_fitness() > at_60.get_fitness()

    def test_direct_on_marking_penalty_above_30pct(self):
        """If >30% of frames are on a marking, harsh 0.3× penalty."""
        on_mark = self._make_car_with_metrics(avg_dev=10, marking_pct=0.40,
                                              max_marking_streak=70)
        clean = self._make_car_with_metrics(avg_dev=10, marking_pct=0.0)
        assert on_mark.get_fitness() < clean.get_fitness() * 0.50

    def test_direct_on_marking_penalty_moderate_15_to_30(self):
        """15–30% on marking → ramp from 1.0 to 0.30."""
        mildly = self._make_car_with_metrics(avg_dev=10, marking_pct=0.20,
                                             max_marking_streak=40)
        clean = self._make_car_with_metrics(avg_dev=10, marking_pct=0.0)
        assert mildly.get_fitness() < clean.get_fitness()
        # But not as harsh as >30%
        harsh = self._make_car_with_metrics(avg_dev=10, marking_pct=0.40,
                                            max_marking_streak=70)
        assert mildly.get_fitness() > harsh.get_fitness()

    def test_direct_on_marking_under_15_no_penalty(self):
        """<15% on marking → no additional penalty (just the avg_dev one)."""
        slightly = self._make_car_with_metrics(avg_dev=10, marking_pct=0.10,
                                               max_marking_streak=10)
        clean = self._make_car_with_metrics(avg_dev=10, marking_pct=0.0)
        # Both should have the same fitness (no direct penalty under 15%)
        assert slightly.get_fitness() == pytest.approx(clean.get_fitness(), rel=0.01)

    def test_transient_marking_crossing_not_penalized(self):
        """Frequent but short marking crossings should be tolerated."""
        crossing = self._make_car_with_metrics(avg_dev=10, marking_pct=0.22,
                                               max_marking_streak=12)
        clean = self._make_car_with_metrics(avg_dev=10, marking_pct=0.0)
        assert crossing.get_fitness() == pytest.approx(clean.get_fitness(), rel=0.02)

    def test_lane_marking_exploit_cannot_compensate_with_obstacles(self):
        """Even dodging 5 obstacles (+400 fit) can't compensate for marking penalty."""
        exploiter = self._make_car_with_metrics(avg_dev=75, obs=5)
        honest = self._make_car_with_metrics(avg_dev=10, obs=0)
        assert honest.get_fitness() > exploiter.get_fitness()

    def test_speed_bonus_high_speed(self):
        """avg_speed >= 60% → 1.15× bonus."""
        fast = self._make_car_with_metrics(speed_ratio=0.8)
        slow = self._make_car_with_metrics(speed_ratio=0.15)
        assert fast.get_fitness() > slow.get_fitness()

    def test_speed_penalty_very_slow(self):
        """avg_speed < 20% → 0.70× penalty."""
        slow = self._make_car_with_metrics(speed_ratio=0.1)
        normal = self._make_car_with_metrics(speed_ratio=0.5)
        assert slow.get_fitness() < normal.get_fitness()

    def test_lane_diversity_bonus(self):
        """Visiting 2+ lanes gives a small additive bonus."""
        multi = self._make_car_with_metrics(lanes_visited={0, 1, 2})
        single = self._make_car_with_metrics(lanes_visited={0})
        assert multi.get_fitness() > single.get_fitness()

    def test_single_lane_no_diversity_bonus(self):
        """Visiting only 1 lane → no bonus."""
        c = self._make_car_with_metrics(lanes_visited={0})
        c2 = self._make_car_with_metrics(lanes_visited=set())
        # Both should get the same base fitness (no diversity bonus for 0 or 1 lane)
        assert c.get_fitness() == pytest.approx(c2.get_fitness(), rel=0.01)

    def test_zigzag_penalty_moderate(self):
        """Excessive zigzagging gets a mild penalty."""
        zigzagger = self._make_car_with_metrics(dist=300, steer_changes=20)
        smooth = self._make_car_with_metrics(dist=300, steer_changes=0)
        assert zigzagger.get_fitness() < smooth.get_fitness()

    def test_zigzag_normal_lane_changes_not_penalized(self):
        """Normal lane changes (low rate) should not trigger zigzag penalty."""
        # 3 direction changes over 300px → rate=0.01, well under threshold of 0.033
        normal = self._make_car_with_metrics(dist=300, steer_changes=3)
        smooth = self._make_car_with_metrics(dist=300, steer_changes=0)
        # Should be identical since rate < threshold
        assert normal.get_fitness() == pytest.approx(smooth.get_fitness(), rel=0.01)

    def test_combined_exploits_fail(self):
        """A car riding markings + dodging obstacles + fast still loses to honest driver."""
        exploiter = self._make_car_with_metrics(
            avg_dev=70, marking_pct=0.40, max_marking_streak=80,
            obs=5, speed_ratio=0.9, dist=400)
        honest = self._make_car_with_metrics(
            avg_dev=10, marking_pct=0.0, obs=1, speed_ratio=0.7, dist=300)
        assert honest.get_fitness() > exploiter.get_fitness()

    def test_marking_rider_loses_even_with_extra_distance(self):
        """Sustained lane-marking riding should not beat an honest centered driver."""
        exploiter = self._make_car_with_metrics(
            avg_dev=28,
            marking_pct=0.42,
            max_marking_streak=90,
            dist=520,
            speed_ratio=0.9,
        )
        honest = self._make_car_with_metrics(
            avg_dev=8,
            marking_pct=0.0,
            max_marking_streak=0,
            dist=360,
            speed_ratio=0.7,
        )
        assert honest.get_fitness() > exploiter.get_fitness()

    def test_edge_riding_penalty_harsh_when_prolonged(self):
        """Prolonged edge riding should be strongly penalized."""
        edge_rider = self._make_car_with_metrics(avg_dev=10, marking_pct=0.0,
                             edge_frames=100, max_edge_streak=80)

        centered = self._make_car_with_metrics(avg_dev=10, marking_pct=0.0)

        assert edge_rider.get_fitness() < centered.get_fitness() * 0.65

    def test_edge_riding_penalty_none_under_threshold(self):
        """Short edge usage under 20% should not trigger edge-riding penalty."""
        slight_edge = self._make_car_with_metrics(avg_dev=10, marking_pct=0.0,
                              edge_frames=30, max_edge_streak=12)

        clean = self._make_car_with_metrics(avg_dev=10, marking_pct=0.0)

        assert slight_edge.get_fitness() == pytest.approx(clean.get_fitness(), rel=0.01)


class TestExploitTrackingInUpdate:
    """Integration-like checks for tracking metrics updated in Car.update()."""

    def test_lane_marking_body_overlap_detected(self):
        """Car body overlapping a marking should increment on-marking frames."""
        road = Road(200, 300, lane_count=3, map_type="straight")
        # Lane 1 center is at x=200, first marking is at x=150.
        # Place car center at 170: center is 20px from marking, so body overlaps.
        c = Car(170, 200, 40, 70, "DUMMY", road=road)
        c.update(road.borders, [], [])
        assert c._total_tracked_frames >= 1
        assert c._on_marking_frames >= 1

    def test_edge_riding_detected(self):
        """Car body near the left/right border should increment edge-riding frames."""
        road = Road(200, 300, lane_count=3, map_type="straight")
        # Put the center close enough to left border to overlap edge band.
        c = Car(road.left + 10, 200, 40, 70, "DUMMY", road=road)
        c.update(road.borders, [], [])
        assert c._total_tracked_frames >= 1
        assert c._near_edge_frames >= 1


# ============================================================================
# Road — lane center
# ============================================================================

class TestRoad:
    def test_lane_centers_are_within_road(self):
        r = Road(200, 360, lane_count=3, map_type="straight")
        for lane in range(3):
            lc = r.get_lane_center(lane, 0)
            assert r.left <= lc <= r.right

    def test_lane_centers_evenly_spaced(self):
        r = Road(200, 300, lane_count=3, map_type="straight")
        centers = [r.get_lane_center(i, 0) for i in range(3)]
        gap1 = centers[1] - centers[0]
        gap2 = centers[2] - centers[1]
        assert abs(gap1 - gap2) < 1e-6

    def test_unsupported_map_falls_back_to_straight(self):
        r = Road(200, 300, lane_count=3, map_type="curved")
        assert r.map_type == "straight"
        assert r.get_lane_center(1, 0) == pytest.approx(r.get_lane_center(1, 500))

    def test_borders_exist(self):
        r = Road(200, 300, map_type="straight")
        assert len(r.borders) == 2  # left and right


# ============================================================================
# Config dataclass
# ============================================================================

class TestSimConfig:
    def test_defaults(self):
        cfg = SimConfig()
        assert cfg.N == 100
        assert cfg.MAP_TYPE == "straight"
        assert cfg.top_k >= 2

    def test_sanitizes_bad_map(self):
        cfg = SimConfig(MAP_TYPE="highway")
        assert cfg.MAP_TYPE == "straight"

    def test_round_trip_json(self):
        """Write to JSON and read back — values should match."""
        cfg = SimConfig(N=25, MUTATION_RATE=0.3, MAP_TYPE="curved")
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(cfg.to_dict(), f)
            path = f.name
        try:
            loaded = SimConfig.from_json(path)
            assert loaded.N == 25
            assert abs(loaded.MUTATION_RATE - 0.3) < 1e-9
            assert loaded.MAP_TYPE == "straight"
        finally:
            os.unlink(path)

    def test_missing_keys_use_defaults(self):
        """A JSON with only some keys should fill the rest from defaults."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"N": 10}, f)
            path = f.name
        try:
            loaded = SimConfig.from_json(path)
            assert loaded.N == 10
            assert loaded.MUTATION_RATE == 0.15  # default
        finally:
            os.unlink(path)

    def test_top_k_property(self):
        cfg = SimConfig(N=100, SELECTION_PERCENT=0.2)
        assert cfg.top_k == 20

    def test_top_k_is_capped_by_population(self):
        cfg = SimConfig(N=1, SELECTION_PERCENT=0.15)
        assert cfg.top_k == 1


# ============================================================================
# GA helpers (mutation / weight-copying smoke tests)
# ============================================================================

class TestGAHelpers:
    def test_copy_brain_preserves_weights(self):
        """After copying, both brains should produce identical output."""
        src = Car(100, 100, 30, 50, "AI", sensor_count=5, network_arch="5,10,8,4")
        dst = Car(100, 100, 30, 50, "AI", sensor_count=5, network_arch="5,10,8,4")
        # Brain input is sensor_count + 4 extra inputs (lane, speed, light data)
        import torch
        brain_in = src.brain.sensor_count  # 5 + 4 = 9
        inp = torch.rand(1, brain_in)
        out_src = src.brain(inp)
        out_dst_before = dst.brain(inp)

        dst.brain.load_state_dict(copy.deepcopy(src.brain.state_dict()))
        out_dst_after = dst.brain(inp)
        assert torch.allclose(out_src, out_dst_after)

    def test_mutate_changes_weights(self):
        c = Car(100, 100, 30, 50, "AI", sensor_count=5, network_arch="5,8,4")
        import torch
        old_params = {k: v.clone() for k, v in c.brain.state_dict().items()}
        c.mutate_brain(mutation_rate=1.0)  # high rate to guarantee change
        new_params = c.brain.state_dict()
        changed = any(not torch.equal(old_params[k], new_params[k]) for k in old_params)
        assert changed

    def test_build_next_generation_handles_single_car_population(self):
        cfg = SimConfig(N=1, SELECTION_PERCENT=0.15)
        road = Road(200, 300, lane_count=3, map_type="straight")
        cars, _ = spawn_ai_population(cfg, road, lane=0)
        cars[0].distance_traveled = 25.0
        cars[0].frames_alive = 20
        ranked = rank_population(cars)

        next_cars, spawn_lane = build_next_generation(
            ranked,
            cfg,
            road,
            mutation_rate=0.1,
            inject_random_pct=0.0,
        )

        assert len(next_cars) == 1
        assert 0 <= spawn_lane < road.lane_count
        assert hasattr(next_cars[0], "brain")

    def test_build_next_generation_is_deterministic_with_seeded_rng(self):
        cfg = SimConfig(N=8, SELECTION_PERCENT=0.25)
        road = Road(200, 300, lane_count=3, map_type="straight")

        torch.manual_seed(2024)
        cars, _ = spawn_ai_population(cfg, road, lane=1, rng=random.Random(11))
        for index, car in enumerate(cars):
            car.distance_traveled = 200.0 - index * 10.0
            car.frames_alive = 100 + index
        ranked = rank_population(cars)

        torch.manual_seed(99)
        next_gen_a, spawn_lane_a = build_next_generation(
            ranked,
            cfg,
            road,
            mutation_rate=0.05,
            inject_random_pct=0.0,
            rng=random.Random(7),
        )

        torch.manual_seed(99)
        next_gen_b, spawn_lane_b = build_next_generation(
            ranked,
            cfg,
            road,
            mutation_rate=0.05,
            inject_random_pct=0.0,
            rng=random.Random(7),
        )

        assert spawn_lane_a == spawn_lane_b
        assert [car.x for car in next_gen_a] == pytest.approx([car.x for car in next_gen_b])
        for car_a, car_b in zip(next_gen_a, next_gen_b):
            for name, tensor_a in car_a.brain.state_dict().items():
                tensor_b = car_b.brain.state_dict()[name]
                assert torch.equal(tensor_a, tensor_b)


# ============================================================================
# Sensor basics (ray count)
# ============================================================================

class TestSensor:
    def test_ray_count_matches_config(self):
        c = Car(100, 100, 30, 50, "AI", sensor_count=7, sensor_length=150, network_arch="7,8,4")
        assert c.sensor.ray_count == 7

    def test_sensor_readings_length_after_update(self):
        """After update with empty borders/traffic, readings should match ray count."""
        c = Car(100, 100, 30, 50, "AI", sensor_count=5, sensor_length=150, network_arch="5,8,4")
        c.sensor.update([], [])
        assert len(c.sensor.readings) == 5

    def test_single_ray_no_crash(self):
        """A sensor with ray_count=1 must not crash (ZeroDivisionError guard)."""
        c = Car(100, 100, 30, 50, "AI", sensor_count=1, sensor_length=150, network_arch="1,8,4")
        c.sensor.update([], [])
        assert len(c.sensor.readings) == 1

    def test_sensor_detects_obstacle(self):
        """Sensor rays should detect obstacles placed directly ahead of the car."""
        c = Car(100, 500, 30, 50, "AI", sensor_count=5, sensor_length=200, network_arch="5,8,4")
        # Place an obstacle directly ahead (lower y = ahead)
        obstacle = {"x": 100, "y": 400, "width": 40, "height": 40}
        c.sensor.update([], [], [obstacle])
        # At least one sensor ray should detect the obstacle
        detections = [r for r in c.sensor.readings if r is not None]
        assert len(detections) > 0, "Sensor should detect an obstacle placed directly ahead"

    def test_sensor_ignores_distant_obstacle(self):
        """Sensor rays should not detect obstacles far outside ray range."""
        c = Car(100, 500, 30, 50, "AI", sensor_count=5, sensor_length=100, network_arch="5,8,4")
        # Place obstacle far away (beyond sensor range)
        obstacle = {"x": 100, "y": -500, "width": 40, "height": 40}
        c.sensor.update([], [], [obstacle])
        detections = [r for r in c.sensor.readings if r is not None]
        assert len(detections) == 0, "Sensor should not detect an obstacle far outside ray range"

    def test_lane_position_input_is_correct_on_straight_road(self):
        road = Road(200, 300, lane_count=3, map_type="straight")
        c = Car(road.get_lane_center(1, 500), 500, 30, 50, "AI", sensor_count=5, road=road)
        sensor_tensor = c.get_sensor_tensor()
        assert sensor_tensor[c.sensor_count].item() == pytest.approx(0.5)


# ============================================================================
# DUMMY car safety
# ============================================================================

class TestDummyCarSafety:
    def test_dummy_has_no_brain(self):
        c = Car(100, 100, 30, 50, "DUMMY")
        assert not hasattr(c, 'brain')

    def test_save_brain_on_dummy_does_not_crash(self):
        c = Car(100, 100, 30, 50, "DUMMY")
        c.save_brain("should_not_exist.pth")  # must not raise

    def test_mutate_brain_on_dummy_does_not_crash(self):
        c = Car(100, 100, 30, 50, "DUMMY")
        c.mutate_brain(mutation_rate=0.5)  # must not raise


# ============================================================================
# Obstacle collision
# ============================================================================

class TestObstacleCollision:
    def test_car_collides_with_obstacle(self):
        """A car sitting on top of an obstacle should be damaged after update."""
        c = Car(100, 100, 30, 50, "DUMMY")
        obstacle = {"x": 100, "y": 100, "width": 40, "height": 40}
        c.update([], [], [obstacle])
        assert c.damaged

    def test_car_misses_distant_obstacle(self):
        """A car far from an obstacle should not be damaged."""
        c = Car(100, 100, 30, 50, "DUMMY")
        obstacle = {"x": 500, "y": 500, "width": 40, "height": 40}
        c.update([], [], [obstacle])
        assert not c.damaged


# ============================================================================
# Brain architecture mismatch safety
# ============================================================================

class TestBrainMismatch:
    def test_load_mismatched_brain_does_not_crash(self):
        """Loading a saved brain with a different architecture must not crash."""
        import torch
        # Save a brain with arch 5,8,4 (actual input = 5+2=7)
        c_old = Car(100, 100, 30, 50, "AI", sensor_count=5, network_arch="5,8,4")
        path = os.path.join(tempfile.gettempdir(), "test_mismatch.pth")
        torch.save(c_old.brain.state_dict(), path)
        try:
            # Load into a brain with different sensor_count — shapes differ
            c_new = Car(100, 100, 30, 50, "AI", sensor_count=7, network_arch="7,10,4")
            c_new.load_brain(path)  # must not raise
            # Brain should still be functional (kept random init)
            brain_in = c_new.brain.sensor_count  # 7 + 2 = 9
            inp = torch.rand(1, brain_in)
            out = c_new.brain(inp)
            assert out.shape == (1, 4)
        finally:
            os.unlink(path)

    def test_load_matching_brain_works(self):
        """Loading a saved brain with matching architecture must apply weights."""
        import torch
        c1 = Car(100, 100, 30, 50, "AI", sensor_count=5, network_arch="5,8,4")
        path = os.path.join(tempfile.gettempdir(), "test_match.pth")
        torch.save(c1.brain.state_dict(), path)
        try:
            c2 = Car(100, 100, 30, 50, "AI", sensor_count=5, network_arch="5,8,4")
            c2.load_brain(path)
            # Weights should now match
            brain_in = c1.brain.sensor_count  # 5 + 4 = 9
            inp = torch.rand(1, brain_in)
            out1 = c1.brain(inp)
            out2 = c2.brain(inp)
            assert torch.allclose(out1, out2)
        finally:
            os.unlink(path)

    def test_save_brain_persists_metadata_in_managed_checkpoint(self):
        c = Car(100, 100, 30, 50, "AI", sensor_count=5, network_arch="5,8,4")
        path = os.path.join(tempfile.gettempdir(), "test_managed_checkpoint.pth")
        try:
            c.save_brain(path, best_fitness=123.4, best_generalization=456.7)
            checkpoint = load_brain_checkpoint(path)
            assert checkpoint.managed
            assert checkpoint.best_fitness == pytest.approx(123.4)
            assert checkpoint.best_generalization == pytest.approx(456.7)
        finally:
            if os.path.exists(path):
                os.unlink(path)

    def test_load_legacy_plain_state_dict_still_works(self):
        import torch
        c_old = Car(100, 100, 30, 50, "AI", sensor_count=5, network_arch="5,8,4")
        path = os.path.join(tempfile.gettempdir(), "test_legacy_checkpoint.pth")
        torch.save(c_old.brain.state_dict(), path)
        try:
            checkpoint = load_brain_checkpoint(path)
            assert not checkpoint.managed
            c_new = Car(100, 100, 30, 50, "AI", sensor_count=5, network_arch="5,8,4")
            c_new.load_brain(path)
            brain_in = c_old.brain.sensor_count
            inp = torch.rand(1, brain_in)
            assert torch.allclose(c_old.brain(inp), c_new.brain(inp))
        finally:
            os.unlink(path)


class TestTrafficLights:
    def test_red_light_only_slows_dummy_traffic(self):
        cfg = SimConfig(TRAFFIC_LIGHT_CYCLE=10, LIGHT_SPACING=500)
        road = Road(200, 300, lane_count=3, map_type="straight")
        dummy = Car(road.get_lane_center(1, 400), 400, 40, 70, "DUMMY", max_speed=3.0)
        ai = Car(road.get_lane_center(1, 400), 400, 40, 70, "AI", road=road)
        dummy.speed = 2.5
        ai.speed = 2.5
        lights = [{"y": 400, "state": "red", "timer": 0}]

        update_traffic_lights(lights, ref_y=400, traffic=[dummy], cfg=cfg, rng=random.Random(0))

        assert dummy.speed <= 0.5
        assert ai.speed == pytest.approx(2.5)

    def test_red_light_inputs_are_exposed_to_brain(self):
        road = Road(200, 300, lane_count=3, map_type="straight")
        ai = Car(road.get_lane_center(1, 500), 500, 40, 70, "AI",
                 sensor_count=5, network_arch="5,8,4", road=road)

        ai.observe_traffic_lights([{"y": 400, "state": "red", "timer": 0}])
        sensor_tensor = ai.get_sensor_tensor()

        assert sensor_tensor[ai.sensor_count + 2].item() > 0.0
        assert sensor_tensor[ai.sensor_count + 3].item() == pytest.approx(1.0)

    def test_waiting_at_red_light_improves_fitness(self):
        road = Road(200, 300, lane_count=3, map_type="straight")
        stopper = Car(road.get_lane_center(1, 500), 500, 40, 70, "AI",
                      sensor_count=5, network_arch="5,8,4", road=road)
        clean = Car(road.get_lane_center(1, 500), 500, 40, 70, "AI",
                    sensor_count=5, network_arch="5,8,4", road=road)
        stopper.distance_traveled = 200.0
        stopper.frames_alive = 100
        stopper.speed = 0.2
        clean.distance_traveled = 200.0
        clean.frames_alive = 100
        clean.speed = 0.2

        for _ in range(10):
            stopper.observe_traffic_lights([{"y": 400, "state": "red", "timer": 0}])

        assert stopper.get_fitness() > clean.get_fitness()

    def test_running_red_light_reduces_fitness(self):
        road = Road(200, 300, lane_count=3, map_type="straight")
        violator = Car(road.get_lane_center(1, 380), 380, 40, 70, "AI",
                       sensor_count=5, network_arch="5,8,4", road=road)
        compliant = Car(road.get_lane_center(1, 380), 380, 40, 70, "AI",
                        sensor_count=5, network_arch="5,8,4", road=road)
        for car in (violator, compliant):
            car.distance_traveled = 200.0
            car.frames_alive = 100
            car._previous_y = 420.0

        violator.observe_traffic_lights([{"y": 400, "state": "red", "timer": 0}])
        compliant.observe_traffic_lights([{"y": 400, "state": "green", "timer": 0}])

        assert violator.get_fitness() + 150.0 < compliant.get_fitness()

    def test_running_red_light_loses_even_with_extra_distance(self):
        road = Road(200, 300, lane_count=3, map_type="straight")
        violator = Car(road.get_lane_center(1, 380), 380, 40, 70, "AI",
                       sensor_count=5, network_arch="5,8,4", road=road)
        compliant = Car(road.get_lane_center(1, 500), 500, 40, 70, "AI",
                        sensor_count=5, network_arch="5,8,4", road=road)

        violator.distance_traveled = 420.0
        violator.frames_alive = 140
        violator.speed = 4.5
        violator.max_speed = 5.0
        violator._previous_y = 420.0

        compliant.distance_traveled = 260.0
        compliant.frames_alive = 140
        compliant.speed = 0.2
        compliant.max_speed = 5.0
        compliant._previous_y = compliant.y

        for _ in range(20):
            compliant.observe_traffic_lights([{"y": 400, "state": "red", "timer": 0}])
        violator.observe_traffic_lights([{"y": 400, "state": "red", "timer": 0}])

        assert compliant.get_fitness() > violator.get_fitness()

    def test_red_light_rush_penalty_is_capped_per_light(self):
        road = Road(200, 300, lane_count=3, map_type="straight")
        car = Car(road.get_lane_center(1, 520), 520, 40, 70, "AI",
                  sensor_count=5, network_arch="5,8,4", road=road, max_speed=5.0)
        car.distance_traveled = 150.0
        car.frames_alive = 80
        car.speed = car.max_speed

        for _ in range(200):
            car.observe_traffic_lights([{"y": 400, "state": "red", "timer": 0}])

        assert car._red_light_rush_penalty <= 24.0 + 1e-9


class TestVisualizer:
    def test_reset_clears_training_history(self):
        viz = NNVisualizer()
        viz.record_generation(120.0, 80.0)
        viz.record_generation(140.0, 90.0)

        viz.reset()

        assert list(viz._best_history) == []
        assert list(viz._avg_history) == []
        assert viz._stale_counter == 0
        assert viz._phase == "Exploration"


class TestWorldModules:
    class _StubRng(random.Random):
        def __init__(self, ints: list[int], floats: list[float] | None = None) -> None:
            super().__init__(0)
            self._ints = list(ints)
            self._floats = list(floats or [])

        def randint(self, a: int, b: int) -> int:
            assert self._ints, "No more stub randint values available"
            value = self._ints.pop(0)
            assert a <= value <= b
            return value

        def uniform(self, a: float, b: float) -> float:
            if self._floats:
                value = self._floats.pop(0)
            else:
                value = (a + b) * 0.5
            assert a <= value <= b
            return value

    def test_visual_world_reset_clears_state(self):
        cfg = SimConfig()
        road = Road(200, 300, lane_count=3, map_type="straight")
        world = VisualWorld(road, cfg, rng=random.Random(0))
        world.traffic.append(Car(road.get_lane_center(0, 450), 450, 40, 70, "DUMMY"))
        world.obstacles.append({"lane": 1, "y": 300.0, "x": road.get_lane_center(1, 300), "width": 60, "height": 40})
        world.traffic_lights.append({"y": 250.0, "state": "red", "timer": 0})

        world.reset()

        assert world.traffic == []
        assert world.obstacles == []
        assert world.traffic_lights == []

    def test_curriculum_world_step_syncs_light_inputs(self):
        cfg = SimConfig(TRAFFIC_LIGHT_CYCLE=100, LIGHT_SPACING=500)
        road = Road(200, 300, lane_count=3, map_type="straight")
        ai = Car(road.get_lane_center(1, 520), 520, 40, 70, "AI",
                 sensor_count=5, network_arch="5,8,4", road=road)
        world = CurriculumWorld(road, cfg, phase=0, start_y=520, rng=random.Random(0))
        world.traffic_lights = [{"y": 420.0, "state": "red", "timer": 0}]

        world.step(ref_y=520.0, ai_cars=[ai])
        sensor_tensor = ai.get_sensor_tensor()

        assert sensor_tensor[ai.sensor_count + 2].item() > 0.0
        assert sensor_tensor[ai.sensor_count + 3].item() == pytest.approx(1.0)

    def test_visual_world_spawn_retries_after_blocked_traffic_slot(self):
        cfg = SimConfig(MAX_TRAFFIC=3)
        road = Road(200, 300, lane_count=3, map_type="straight")
        world = VisualWorld(
            road,
            cfg,
            rng=self._StubRng(
                ints=[0, 500, 1, 650],
                floats=[3.0],
            ),
        )
        blocked_y = 1000 - 500
        world.traffic.append(
            Car(road.get_lane_center(0, blocked_y), blocked_y, 40, 70, "DUMMY", max_speed=3.0)
        )

        world._spawn_traffic(1000.0)

        assert len(world.traffic) == 2
        spawned = world.traffic[-1]
        assert spawned.x == pytest.approx(road.get_lane_center(1, 350.0))


class TestTorchBrain:
    def test_bias_forward_handles_short_output_layers(self):
        brain = TorchBrain(sensor_count=9, output_size=3, network_arch="9,6,3")
        sample = torch.rand(1, 9)
        output = brain(sample)

        assert output.shape == (1, 3)
        assert brain.layers[-1].bias[0].item() == pytest.approx(1.0)


# ============================================================================
# Point-in-polygon containment (small polygon fully inside large polygon)
# ============================================================================

class TestPointInPolygon:
    """Tests for the containment case in _polygons_intersect."""

    def _make_car(self):
        return Car(100, 100, 30, 50, "DUMMY")

    def test_small_polygon_inside_large(self):
        """A small polygon fully inside a large one should register as intersecting."""
        c = self._make_car()
        large = [(0, 0), (100, 0), (100, 100), (0, 100)]
        small = [(30, 30), (60, 30), (60, 60), (30, 60)]
        assert c._polygons_intersect(large, small)

    def test_large_polygon_contains_small(self):
        """Same as above but arguments reversed — should also detect overlap."""
        c = self._make_car()
        large = [(0, 0), (100, 0), (100, 100), (0, 100)]
        small = [(30, 30), (60, 30), (60, 60), (30, 60)]
        assert c._polygons_intersect(small, large)

    def test_point_inside_polygon(self):
        """Direct test of _point_in_polygon for a point clearly inside."""
        inside = Car._point_in_polygon((50, 50),
                                        [(0, 0), (100, 0), (100, 100), (0, 100)])
        assert inside

    def test_point_outside_polygon(self):
        """Direct test of _point_in_polygon for a point clearly outside."""
        outside = Car._point_in_polygon((200, 200),
                                         [(0, 0), (100, 0), (100, 100), (0, 100)])
        assert not outside


# ============================================================================
# New config fields – defaults and validation
# ============================================================================

class TestNewConfigFields:
    """Tests for config fields added after the initial release."""

    def test_fitness_weight_defaults(self):
        cfg = SimConfig()
        assert cfg.SURVIVAL_WEIGHT == 0.1
        assert cfg.OBSTACLE_BONUS == 80.0

    def test_stall_defaults(self):
        cfg = SimConfig()
        assert cfg.STALL_FRAMES_1 == 60
        assert cfg.STALL_DIST_1 == 5.0
        assert cfg.STALL_FRAMES_2 == 200
        assert cfg.STALL_DIST_2 == 30.0

    def test_visual_sim_defaults(self):
        cfg = SimConfig()
        assert cfg.TRAFFIC_LIGHT_CYCLE == 180
        assert cfg.MAX_OBSTACLES == 10
        assert cfg.GEN_TIMEOUT_FRAMES == 900
        assert cfg.LIGHT_SPACING == 1200

    def test_stall_validation_clamps_negative(self):
        cfg = SimConfig(STALL_FRAMES_1=-5, STALL_DIST_1=-10.0)
        assert cfg.STALL_FRAMES_1 >= 1
        assert cfg.STALL_DIST_1 >= 0.0

    def test_survival_weight_clamps_negative(self):
        cfg = SimConfig(SURVIVAL_WEIGHT=-1.0)
        assert cfg.SURVIVAL_WEIGHT >= 0.0

    def test_gen_timeout_has_minimum(self):
        """GEN_TIMEOUT_FRAMES should never go below 60 (safety minimum)."""
        cfg = SimConfig(GEN_TIMEOUT_FRAMES=10)
        assert cfg.GEN_TIMEOUT_FRAMES >= 60

    def test_max_obstacles_at_least_one(self):
        cfg = SimConfig(MAX_OBSTACLES=0)
        assert cfg.MAX_OBSTACLES >= 1

    def test_new_fields_in_saved_keys(self):
        """All new fields should be included in JSON serialization."""
        cfg = SimConfig()
        d = cfg.to_dict()
        for key in ("SURVIVAL_WEIGHT", "OBSTACLE_BONUS", "STALL_FRAMES_1",
                     "STALL_DIST_1", "STALL_FRAMES_2", "STALL_DIST_2",
                     "TRAFFIC_LIGHT_CYCLE", "MAX_OBSTACLES", "GEN_TIMEOUT_FRAMES"):
            assert key in d, f"{key} missing from to_dict()"


# ============================================================================
# Spatial index (Road border bucketing)
# ============================================================================

class TestSpatialIndex:
    def test_straight_map_no_buckets(self):
        """Straight maps should have no spatial index (only 2-point borders)."""
        r = Road(200, 300, lane_count=3, map_type="straight")
        assert r.border_buckets is None

    def test_unsupported_map_still_has_no_buckets(self):
        """Unsupported map types now normalize to the straight-road implementation."""
        r = Road(200, 300, lane_count=3, map_type="random")
        assert r.map_type == "straight"
        assert r.border_buckets is None

    def test_straight_fallback_returns_one_segment(self):
        """Straight-map fallback should return exactly 1 segment tuple."""
        r = Road(200, 300, lane_count=3, map_type="straight")
        segs = r.get_nearby_segments(0, 0, 300)
        assert len(segs) == 1

