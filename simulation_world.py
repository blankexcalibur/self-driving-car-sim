"""
Shared world/environment orchestration for both the visual sim and trainer.

The project now keeps traffic, obstacles, and traffic lights in one place so
the interactive demo and headless training stay aligned on world behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import TypedDict

from car import Car
from config import SimConfig
from road import Road
from traffic_light_utils import update_traffic_lights


class ObstacleSpec(TypedDict):
    id: int
    lane: int
    y: float
    x: float
    width: int
    height: int


# Monotonic counter ensures every obstacle gets a globally unique identity,
# avoiding the fragile (x, y) float-tuple approach.
_obstacle_id_counter: int = 0


def _next_obs_id() -> int:
    """Return a fresh, globally unique obstacle ID."""
    global _obstacle_id_counter
    _obstacle_id_counter += 1
    return _obstacle_id_counter


class TrafficLightState(TypedDict):
    y: float
    state: str
    timer: int


MAX_SPAWN_ATTEMPTS = 6


def obstacle_width() -> int:
    """Return the shared obstacle width used across visual and headless modes."""
    return 60


def _sync_ai_light_inputs(cars: list[Car],
                          traffic_lights: list[TrafficLightState]) -> None:
    for car in cars:
        if car.control_type == "AI" and not car.damaged:
            car.observe_traffic_lights(traffic_lights)


def _apply_lane_following_speed_limits(traffic: list[Car], ai_cars: list[Car],
                                       road: Road) -> None:
    """Slow NPC traffic for blockers directly ahead in the same lane."""
    lane_width: float = road.width / road.lane_count
    alive_ai: list[Car] = [car for car in ai_cars if not car.damaged]
    for npc in traffic:
        ahead_traffic: list[Car] = [
            other for other in traffic
            if other is not npc
            and abs(other.x - npc.x) < lane_width * 0.6
            and 0 < npc.y - other.y < 100
        ]
        ahead_ai: list[Car] = [
            car for car in alive_ai
            if abs(car.x - npc.x) < lane_width * 0.6
            and 0 < npc.y - car.y < 100
        ]
        if ahead_traffic or ahead_ai:
            npc.speed = min(npc.speed, 0.5)
        else:
            npc.speed = min(npc.speed + npc.acceleration, npc.max_speed)


def _update_traffic_cars(traffic: list[Car], road: Road) -> None:
    for npc in traffic:
        others: list[Car] = [other for other in traffic if other is not npc]
        npc.update(road.borders, others)
    traffic[:] = [npc for npc in traffic if not npc.damaged]


def make_obstacle_course(road: Road, start_y: float, phase: int,
                         rng: random.Random | None = None) -> list[ObstacleSpec]:
    """Create a curriculum obstacle course ahead of the spawn point."""
    rand: random.Random = rng or random
    obstacles: list[ObstacleSpec] = []
    lanes: int = road.lane_count
    obs_w: int = obstacle_width()

    if phase == 0:
        return obstacles

    if phase == 1:
        n_obs: int = rand.randint(6, 10)
        spacing: int = rand.randint(380, 500)
        first_offset: int = 600
        prev_lane: int = -1
        for index in range(n_obs):
            available: list[int] = [lane for lane in range(lanes) if lane != prev_lane]
            lane = rand.choice(available)
            prev_lane = lane
            y = start_y - first_offset - index * spacing
            lc = road.get_lane_center(lane, y)
            obstacles.append(
                {"id": _next_obs_id(), "lane": lane, "y": y, "x": lc, "width": obs_w, "height": 40}
            )
        return obstacles

    if phase == 2:
        n_obs = rand.randint(12, 18)
        spacing = rand.randint(280, 380)
        first_offset = 450
        for index in range(n_obs):
            y = start_y - first_offset - index * spacing
            if rand.random() < 0.30:
                blocked: list[int] = rand.sample(range(lanes), min(2, lanes - 1))
            else:
                blocked = [rand.randint(0, lanes - 1)]
            for lane in blocked:
                lc = road.get_lane_center(lane, y)
                obstacles.append(
                    {"id": _next_obs_id(), "lane": lane, "y": y, "x": lc, "width": obs_w, "height": 40}
                )
        return obstacles

    n_obs = rand.randint(20, 30)
    first_offset = 350
    for index in range(n_obs):
        spacing = rand.randint(200, 320)
        y = start_y - first_offset - index * spacing - rand.randint(0, 40)
        if rand.random() < 0.45:
            blocked = rand.sample(range(lanes), min(2, lanes - 1))
        else:
            blocked = [rand.randint(0, lanes - 1)]
        for lane in blocked:
            lc = road.get_lane_center(lane, y)
            obstacles.append(
                {"id": _next_obs_id(), "lane": lane, "y": y, "x": lc, "width": obs_w, "height": 40}
            )
    return obstacles


def make_traffic_course(road: Road, start_y: float, phase: int, cfg: SimConfig,
                        rng: random.Random | None = None) -> list[Car]:
    """Pre-place slow traffic cars for curriculum phases 2+."""
    rand: random.Random = rng or random
    traffic: list[Car] = []
    if phase < 2:
        return traffic

    lanes: int = road.lane_count
    n_traffic: int = rand.randint(3, 5) if phase == 2 else rand.randint(5, 8)
    positions_used: set[tuple[int, int]] = set()
    for _ in range(n_traffic):
        lane: int = rand.randint(0, lanes - 1)
        y: float = start_y - rand.randint(500, 3500)
        key: tuple[int, int] = (lane, round(y / 200))
        if key in positions_used:
            continue
        positions_used.add(key)
        lc: float = road.get_lane_center(lane, y)
        speed_factor: float = 0.4 if phase == 2 else 0.6
        spd: float = rand.uniform(cfg.TRAFFIC_SPEED_MIN, cfg.TRAFFIC_SPEED_MAX) * speed_factor
        traffic.append(Car(lc, y, 40, 70, "DUMMY", max_speed=spd))
    return traffic


@dataclass
class VisualWorld:
    road: Road
    cfg: SimConfig
    rng: random.Random = field(default_factory=random.Random)
    traffic: list[Car] = field(default_factory=list)
    obstacles: list[ObstacleSpec] = field(default_factory=list)
    traffic_lights: list[TrafficLightState] = field(default_factory=list)

    def reset(self) -> None:
        self.traffic.clear()
        self.obstacles.clear()
        self.traffic_lights.clear()

    def step(self, ref_y: float, ai_cars: list[Car]) -> None:
        self._spawn_traffic(ref_y)
        _apply_lane_following_speed_limits(self.traffic, ai_cars, self.road)
        _update_traffic_cars(self.traffic, self.road)
        self._spawn_obstacle(ref_y)
        update_traffic_lights(self.traffic_lights, ref_y, self.traffic, self.cfg, self.rng)
        _sync_ai_light_inputs(ai_cars, self.traffic_lights)

    def _can_place_traffic(self, x_pos: float, y_pos: float) -> bool:
        for traffic_car in self.traffic:
            if abs(traffic_car.y - y_pos) < 100 and abs(traffic_car.x - x_pos) < 40:
                return False
        return True

    def _spawn_traffic(self, ref_y: float) -> None:
        if len(self.traffic) < self.cfg.MAX_TRAFFIC:
            for _ in range(MAX_SPAWN_ATTEMPTS):
                lane: int = self.rng.randint(0, self.road.lane_count - 1)
                y_pos: float = ref_y - self.rng.randint(400, 1200)
                lc: float = self.road.get_lane_center(lane, y_pos)
                if not self._can_place_traffic(lc, y_pos):
                    continue
                spd: float = self.rng.uniform(
                    self.cfg.TRAFFIC_SPEED_MIN, self.cfg.TRAFFIC_SPEED_MAX
                )
                self.traffic.append(Car(lc, y_pos, 40, 70, "DUMMY", max_speed=spd))
                break
        self.traffic[:] = [traffic_car for traffic_car in self.traffic if traffic_car.y <= ref_y + 800]

    def _can_place_obstacle(self, lane: int, x_pos: float, y_pos: float) -> bool:
        min_y_gap: int = 200
        min_any_gap: int = 100
        for obs in self.obstacles:
            if obs["lane"] == lane and abs(obs["y"] - y_pos) < min_y_gap:
                return False
            if abs(obs["y"] - y_pos) < min_any_gap and abs(obs["x"] - x_pos) < 60:
                return False

        blocked_lanes: set[int] = {
            obs["lane"] for obs in self.obstacles if abs(obs["y"] - y_pos) < 150
        }
        blocked_lanes.add(lane)
        return len(blocked_lanes) < self.road.lane_count

    def _spawn_obstacle(self, ref_y: float) -> None:
        if len(self.obstacles) >= self.cfg.MAX_OBSTACLES:
            self.obstacles[:] = [obs for obs in self.obstacles if obs["y"] <= ref_y + 800]
            return
        if self.cfg.OBSTACLE_FREQ <= 0 or self.rng.random() >= self.cfg.OBSTACLE_FREQ:
            self.obstacles[:] = [obs for obs in self.obstacles if obs["y"] <= ref_y + 800]
            return

        for _ in range(MAX_SPAWN_ATTEMPTS):
            lane: int = self.rng.randint(0, self.road.lane_count - 1)
            y_pos: float = ref_y - self.rng.randint(800, 2000)
            lc: float = self.road.get_lane_center(lane, y_pos)
            if not self._can_place_obstacle(lane, lc, y_pos):
                continue
            self.obstacles.append(
                {
                    "id": _next_obs_id(),
                    "lane": lane,
                    "y": y_pos,
                    "x": lc,
                    "width": obstacle_width(),
                    "height": 60,
                }
            )
            break
        self.obstacles[:] = [obs for obs in self.obstacles if obs["y"] <= ref_y + 800]


@dataclass
class CurriculumWorld:
    road: Road
    cfg: SimConfig
    phase: int
    start_y: float
    rng: random.Random = field(default_factory=random.Random)
    traffic: list[Car] = field(init=False, default_factory=list)
    obstacles: list[ObstacleSpec] = field(init=False, default_factory=list)
    traffic_lights: list[TrafficLightState] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.obstacles = make_obstacle_course(self.road, self.start_y, self.phase, self.rng)
        self.traffic = make_traffic_course(self.road, self.start_y, self.phase, self.cfg, self.rng)
        self.traffic_lights = []

    def step(self, ref_y: float, ai_cars: list[Car]) -> None:
        _apply_lane_following_speed_limits(self.traffic, ai_cars, self.road)
        _update_traffic_cars(self.traffic, self.road)
        update_traffic_lights(self.traffic_lights, ref_y, self.traffic, self.cfg, self.rng)
        if self.phase >= 3:
            self._spawn_extra_obstacle(ref_y)
            self._spawn_extra_traffic(ref_y)
        _sync_ai_light_inputs(ai_cars, self.traffic_lights)

    def _spawn_extra_obstacle(self, ref_y: float) -> None:
        if len(self.obstacles) >= 40 or self.rng.random() >= 0.04:
            self.obstacles[:] = [obs for obs in self.obstacles if obs["y"] <= ref_y + 800]
            return

        for _ in range(MAX_SPAWN_ATTEMPTS):
            lane: int = self.rng.randint(0, self.road.lane_count - 1)
            y_pos: float = ref_y - self.rng.randint(500, 1200)
            lc: float = self.road.get_lane_center(lane, y_pos)
            nearby_lanes: set[int] = {
                obs["lane"] for obs in self.obstacles if abs(obs["y"] - y_pos) < 150
            }
            nearby_lanes.add(lane)
            if len(nearby_lanes) >= self.road.lane_count:
                continue
            self.obstacles.append(
                {
                    "id": _next_obs_id(),
                    "lane": lane,
                    "y": y_pos,
                    "x": lc,
                    "width": obstacle_width(),
                    "height": 40,
                }
            )
            break
        self.obstacles[:] = [obs for obs in self.obstacles if obs["y"] <= ref_y + 800]

    def _spawn_extra_traffic(self, ref_y: float) -> None:
        if len(self.traffic) >= 8 or self.rng.random() >= 0.02:
            self.traffic[:] = [traffic_car for traffic_car in self.traffic if traffic_car.y <= ref_y + 800]
            return

        for _ in range(MAX_SPAWN_ATTEMPTS):
            lane: int = self.rng.randint(0, self.road.lane_count - 1)
            y_pos: float = ref_y - self.rng.randint(400, 1000)
            lc: float = self.road.get_lane_center(lane, y_pos)
            if any(abs(traffic_car.y - y_pos) < 100 and abs(traffic_car.x - lc) < 40
                   for traffic_car in self.traffic):
                continue
            spd: float = self.rng.uniform(self.cfg.TRAFFIC_SPEED_MIN, self.cfg.TRAFFIC_SPEED_MAX)
            self.traffic.append(Car(lc, y_pos, 40, 70, "DUMMY", max_speed=spd))
            break
        self.traffic[:] = [traffic_car for traffic_car in self.traffic if traffic_car.y <= ref_y + 800]
