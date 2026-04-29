"""
Car module — defines the Car class used for both AI and traffic (DUMMY) vehicles.

Each car has:
  - Physics-based movement (acceleration, friction, steering)
  - Polygon-based collision detection against road borders and other cars
  - A Sensor (ray-cast) for perceiving the environment
  - A TorchBrain neural network (AI cars only) that maps sensor inputs to controls
  - Methods to save/load/mutate the brain for genetic-algorithm evolution
"""

from torch_brain import TorchBrain
from car_sprites import make_car_sprites
from checkpoint_utils import load_brain_checkpoint, save_brain_checkpoint
from sensor import Sensor
import torch
import pygame
import math
import random as _rnd

# ---------------------------------------------------------------------------
# Physics constants (shared by all cars)
# ---------------------------------------------------------------------------
ACCELERATION = 0.2
FRICTION = 0.05
STEER_RATE = 0.03      # radians per frame when turning
MAX_STEER_ANGLE = math.pi / 6   # ±30° — enough for lane changes, prevents U-turns
ANGLE_RETURN_RATE = 0.015  # steering drifts back to 0 when not turning (self-centering)

# Pre-render sprites once per (width, height) combo (shared across Car instances)
_SPRITES: dict = {}
TRAFFIC_LIGHT_AWARENESS_RANGE = 360.0
RED_LIGHT_STOP_ZONE_MIN = 20.0
RED_LIGHT_STOP_ZONE_MAX = 170.0
RED_LIGHT_STOP_SPEED = 0.9
RED_LIGHT_WAIT_REWARD_CAP = 90
RED_LIGHT_RUSH_ZONE = 260.0
RED_LIGHT_WAIT_FRAME_BONUS = 4.0
RED_LIGHT_RUSH_PENALTY_SCALE = 24.0
RED_LIGHT_RUSH_PER_LIGHT_CAP = 24.0
RED_LIGHT_VIOLATION_PENALTY = 1400.0
EXTRA_INPUT_LABELS: tuple[str, str, str, str] = ("Ln", "Sp", "Lt", "Rd")
FITNESS_MIN_PROGRESS = 10.0
FITNESS_SPEED_MULTIPLIER_BASE = 0.80
FITNESS_SPEED_MULTIPLIER_RANGE = 0.30
FITNESS_DEFAULT_LANE_HALF_WIDTH = 75.0
FITNESS_LANE_TOLERANCE_FRACTION = 0.10
FITNESS_LANE_PENALTY_DIVISOR_FRACTION = 0.08
FITNESS_CENTER_BONUS_FRACTION = 0.28
FITNESS_CENTER_BONUS_SCALE = 7.5
FITNESS_MARKING_RATIO_DEADBAND = 0.10
FITNESS_MARKING_RATIO_SCALE = 520.0
FITNESS_MARKING_STREAK_FREE = 18.0
FITNESS_MARKING_STREAK_SCALE = 2.4
FITNESS_MARKING_EXPLOIT_RATIO_THRESHOLD = 0.20
FITNESS_MARKING_EXPLOIT_RATIO_SCALE = 5200.0
FITNESS_MARKING_EXPLOIT_STREAK_FREE = 26.0
FITNESS_MARKING_EXPLOIT_STREAK_SCALE = 8.0
FITNESS_EDGE_RATIO_DEADBAND = 0.10
FITNESS_EDGE_RATIO_SCALE = 240.0
FITNESS_EDGE_STREAK_FREE = 24.0
FITNESS_EDGE_STREAK_SCALE = 1.4
FITNESS_LANE_BONUS_PER_EXTRA_LANE = 12.0
FITNESS_ZIGZAG_RATE_FREE = 0.03
FITNESS_ZIGZAG_SCALE = 900.0


def _get_sprites(w: int, h: int) -> dict:
    key = (w, h)
    if key not in _SPRITES:
        _SPRITES[key] = make_car_sprites(w, h)
    return _SPRITES[key]

class Car:
    def __init__(self, x: float, y: float, width: int, height: int,
                 control_type: str = "AI", max_speed: float = 6,
                 sensor_count: int = 7, sensor_length: int = 250,
                 network_arch: str | None = None, road=None,
                 survival_weight: float = 0.1, obstacle_bonus: float = 80.0,
                 stall_frames_1: int = 60, stall_dist_1: float = 5.0,
                 stall_frames_2: int = 200, stall_dist_2: float = 30.0,
                 **_kwargs) -> None:
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.control_type = control_type
        self.sensor_count = sensor_count
        self.sensor_length = sensor_length
        self.road = road  # reference to Road for lane-centering fitness
        # The brain receives sensor_count rays + 4 extra inputs:
        # lane position, speed, traffic-light proximity, red-light flag.
        self.survival_weight = survival_weight   # frames_alive multiplier in fitness
        self.obstacle_bonus = obstacle_bonus     # flat bonus per obstacle passed
        self.stall_frames_1 = stall_frames_1     # non-starter kill: frames threshold
        self.stall_dist_1 = stall_dist_1         # non-starter kill: distance threshold (px)
        self.stall_frames_2 = stall_frames_2     # slow-mover kill: frames threshold
        self.stall_dist_2 = stall_dist_2         # slow-mover kill: distance threshold (px)
        brain_input_size = sensor_count + len(EXTRA_INPUT_LABELS)
        if control_type == "AI":
            if network_arch is not None:
                try:
                    arch_list = [int(x) for x in network_arch.split(",")]
                    # Auto-adjust input layer if it doesn't match actual input count
                    if arch_list[0] != brain_input_size:
                        print(f"[INFO] NETWORK_ARCH input layer auto-adjusted: "
                              f"{arch_list[0]} → {brain_input_size} "
                              f"(sensor_count={sensor_count} + {self._extra_input_count()} extra inputs)")
                        arch_list[0] = brain_input_size
                    adjusted_arch = ",".join(str(x) for x in arch_list)
                    self.brain = TorchBrain(sensor_count=brain_input_size, network_arch=adjusted_arch, output_size=4)
                except Exception as e:
                    print(f"[ERROR] Invalid network_arch '{network_arch}': {e}. Using default architecture.")
                    self.brain = TorchBrain(sensor_count=brain_input_size, output_size=4)
            else:
                self.brain = TorchBrain(sensor_count=brain_input_size, output_size=4)
        
        self.speed = 0
        self.acceleration = ACCELERATION
        self.max_speed = max_speed
        self.friction = FRICTION
        self.angle = 0
        self.damaged = False

        # --- Fitness tracking ---
        self.spawn_y = y                # Remember where we started
        self.frames_alive = 0           # Ticks survived before crashing
        self.distance_traveled = 0.0    # Cumulative forward (upward) distance
        self.obstacles_passed = 0        # Count of obstacles successfully passed (for fitness)
        self._passed_obstacle_ids: set = set()  # Track which obstacles we already counted
        self._lane_deviation_sum = 0.0  # Cumulative distance from nearest lane center
        self._lane_deviation_samples = 0  # Number of samples for averaging
        self._speed_sum = 0.0           # Cumulative speed for avg-speed fitness
        self._speed_samples = 0
        self._on_marking_frames = 0     # Frames where car BODY overlaps a lane marking
        self._near_edge_frames = 0      # Frames where car BODY rides near road edge
        self._marking_streak = 0        # Current consecutive on-marking frames
        self._max_marking_streak = 0    # Longest consecutive on-marking streak
        self._edge_streak = 0           # Current consecutive edge-riding frames
        self._max_edge_streak = 0       # Longest consecutive edge-riding streak
        self._total_tracked_frames = 0  # Total frames tracked (for on-marking %)
        self._lanes_visited: set = set()  # Unique lane indices the car has driven in
        self._steer_changes = 0         # Count of steering direction reversals (zigzag)
        self._last_steer_dir = 0        # -1=left, 0=straight, 1=right (for zigzag detection)
        self._previous_y = y
        self._light_proximity = 0.0
        self._red_light_ahead = 0.0
        self._red_light_wait_frames = 0
        self._red_light_wait_frames_by_id: dict[int, int] = {}
        self._red_light_violations = 0
        self._red_light_violations_by_id: set[int] = set()
        self._red_light_rush_penalty = 0.0
        self._red_light_rush_penalty_by_id: dict[int, float] = {}

        self.sensor = Sensor(self, ray_count=sensor_count, ray_length=sensor_length)
        self.polygon = self._create_polygon() # This will hold our 4 corners

        # Use procedurally-drawn car sprites (Lambo for AI, sedan for traffic)
        self._sprite_cache = _get_sprites(self.width, self.height)

        # Random traffic color for DUMMY cars (visual variety)
        _dummy_keys = [k for k in self._sprite_cache if k.startswith("dummy")]
        self._dummy_sprite_key = _rnd.choice(_dummy_keys) if _dummy_keys else "dummy"

        # Extra inputs appended after sensor rays:
        #   [0] normalized lane position (0.0 = left edge, 1.0 = right edge)
        #   [1] normalized speed (current speed / max_speed)
        #   [2] upcoming traffic-light proximity (0.0 = none/far, 1.0 = at line)
        #   [3] red-light flag for the nearest upcoming light (0.0 or 1.0)
        self._extra_inputs = len(EXTRA_INPUT_LABELS)
        # Pre-allocated tensor buffer for sensor data + extra inputs
        self._sensor_buffer = torch.zeros(sensor_count + self._extra_inputs, dtype=torch.float32)

        # Initialize AI controls for all cars
        self.ai_controls = {
            "forward": False,
            "left": False,
            "right": False,
            "reverse": False
        }

    def update(self, road_borders: list, traffic: list["Car"],
               obstacles: list[dict] | None = None) -> None:
        """Update physics, polygon, damage, and sensors.

        Brain inference is separate — see apply_brain_outputs().
        Optimised to minimise allocations on low-end CPUs.
        """
        if obstacles is None:
            obstacles = []
        if not self.damaged:
            old_y = self.y
            self._previous_y = old_y
            self._move()
            self.polygon = self._create_polygon()
            # Track fitness metrics
            self.frames_alive += 1
            # Only count forward (upward = decreasing y) movement as positive distance
            dy = old_y - self.y
            if dy > 0:
                self.distance_traveled += dy

            # Track lane-centering deviation (how far from nearest lane center)
            if self.road is not None:
                min_dev = float('inf')
                best_lane = 0
                lane_w = self.road.width / self.road.lane_count
                for li in range(self.road.lane_count):
                    lc = self.road.get_lane_center(li, self.y)
                    dev = abs(self.x - lc)
                    if dev < min_dev:
                        min_dev = dev
                        best_lane = li
                self._lane_deviation_sum += min_dev
                self._lane_deviation_samples += 1

                # Track unique lanes visited (for lane-diversity bonus)
                # Only count as "in lane" if reasonably centered (within 40% of lane width)
                if min_dev < lane_w * 0.40:
                    self._lanes_visited.add(best_lane)

                # Direct on-marking detection using BODY overlap, not only center.
                # This blocks the classic exploit where the car straddles the
                # marking with its body while keeping center slightly off-line.
                marking_half_band = (self.width * 0.5) + 10
                on_marking = False
                for mi in range(1, self.road.lane_count):
                    # Delegate to Road — single source of truth for marking geometry.
                    marking_x = self.road.get_marking_x(mi, self.y)
                    if abs(self.x - marking_x) < marking_half_band:
                        on_marking = True
                        break
                self._total_tracked_frames += 1
                if on_marking:
                    self._on_marking_frames += 1
                    self._marking_streak += 1
                    if self._marking_streak > self._max_marking_streak:
                        self._max_marking_streak = self._marking_streak
                else:
                    self._marking_streak = 0

                # Edge-riding guard: if the car body hugs a road border for too
                # long, penalize it. This prevents a different exploit where cars
                # avoid central traffic by riding the extreme shoulder.
                dist_left = abs(self.x - self.road.left)
                dist_right = abs(self.road.right - self.x)
                edge_band = (self.width * 0.5) + 6
                if dist_left < edge_band or dist_right < edge_band:
                    self._near_edge_frames += 1
                    self._edge_streak += 1
                    if self._edge_streak > self._max_edge_streak:
                        self._max_edge_streak = self._edge_streak
                else:
                    self._edge_streak = 0

            # Track steering direction changes (zigzag detection)
            if self.ai_controls["left"] and not self.ai_controls["right"]:
                cur_dir = -1
            elif self.ai_controls["right"] and not self.ai_controls["left"]:
                cur_dir = 1
            else:
                cur_dir = 0
            if cur_dir != 0 and self._last_steer_dir != 0 and cur_dir != self._last_steer_dir:
                self._steer_changes += 1
            if cur_dir != 0:
                self._last_steer_dir = cur_dir

            # Track speed for average-speed fitness component
            self._speed_sum += max(0.0, self.speed)
            self._speed_samples += 1

            # --- Stall timeout: kill cars that haven't moved ---
            # Prevents non-starters (random brains that never fire "forward")
            # from keeping a generation alive indefinitely.
            # Phase 1: Early kill — no movement at all after 60 frames
            if self.frames_alive > self.stall_frames_1 and self.distance_traveled < self.stall_dist_1:
                self.damaged = True
            # Phase 2: Slow-mover kill — barely moving after 200 frames
            # Catches cars that crept forward a few pixels then stopped
            if self.frames_alive > self.stall_frames_2 and self.distance_traveled < self.stall_dist_2:
                self.damaged = True

            # --- Collision detection (spatial-filtered) ---
            # 1) Road borders (only check if not already damaged by stall timeout)
            if not self.damaged and self._assess_damage_borders(road_borders):
                self.damaged = True

            # 2) Nearby traffic cars
            if not self.damaged:
                for t in traffic:
                    if abs(t.y - self.y) < 150 and abs(t.x - self.x) < 150:
                        if self._polygons_intersect(self.polygon, t.polygon):
                            self.damaged = True
                            break

            # 3) Nearby obstacles (polygon intersection, rotation-correct)
            if not self.damaged:
                for o in obstacles:
                    if abs(o["y"] - self.y) < 120 and abs(o["x"] - self.x) < 120:
                        ox, oy = o["x"], o["y"]
                        hw, hh = o["width"] / 2, o["height"] / 2
                        obs_poly = [
                            (ox - hw, oy - hh), (ox + hw, oy - hh),
                            (ox + hw, oy + hh), (ox - hw, oy + hh),
                        ]
                        if self._polygons_intersect(self.polygon, obs_poly):
                            self.damaged = True
                            break

            # --- Track obstacles successfully passed (for fitness bonus) ---
            if not self.damaged:
                for o in obstacles:
                    # Obstacle is "passed" when its center is behind the car
                    # (car.y is less than obstacle.y — car moved upward past it)
                    obs_id = o.get("id", id(o))
                    if obs_id not in self._passed_obstacle_ids and self.y < o["y"] - 40:
                        self._passed_obstacle_ids.add(obs_id)
                        self.obstacles_passed += 1

            # If just crashed this frame, zero out controls and speed immediately
            if self.damaged:
                self.speed = 0
                self.ai_controls = {
                    "forward": False, "left": False,
                    "right": False, "reverse": False,
                }

        # Only update sensors for ALIVE AI cars (skip damaged — saves CPU)
        if self.control_type == "AI" and not self.damaged:
            sl = self.sensor_length + 100
            nearby_for_sensor = [t for t in traffic
                                 if abs(t.y - self.y) < sl and abs(t.x - self.x) < sl]
            nearby_obstacles = [o for o in obstacles
                                if abs(o["y"] - self.y) < sl and abs(o["x"] - self.x) < sl]
            self.sensor.update(road_borders, nearby_for_sensor, nearby_obstacles)

    def get_sensor_tensor(self) -> "torch.Tensor":
        """Return sensor readings plus road/state inputs as a 1-D float tensor.

        Layout: [ray_0, ray_1, ..., ray_N, lane_pos, norm_speed, light_prox, red_light]
          - ray_i: 1 - offset (0 = nothing detected, 1 = touching)
          - lane_pos: 0.0 = left road edge, 1.0 = right road edge
          - norm_speed: current speed / max_speed (0..1)
          - light_prox: 0.0 = no nearby light, 1.0 = at the light line
          - red_light: 1.0 when the nearest upcoming light is red, else 0.0
        """
        buf = self._sensor_buffer
        for i, r in enumerate(self.sensor.readings):
            buf[i] = (1.0 - r["offset"]) if r is not None else 0.0

        # Lane position: where the car is across the road width (0..1)
        if self.road is not None:
            road_left = self.road.left
            road_right = self.road.right
            road_w = road_right - road_left
            if road_w > 0:
                buf[self.sensor_count] = max(0.0, min(1.0, (self.x - road_left) / road_w))
            else:
                buf[self.sensor_count] = 0.5
        else:
            buf[self.sensor_count] = 0.5

        # Normalised speed
        buf[self.sensor_count + 1] = max(0.0, min(1.0, self.speed / self.max_speed)) if self.max_speed > 0 else 0.0
        buf[self.sensor_count + 2] = self._light_proximity
        buf[self.sensor_count + 3] = self._red_light_ahead

        return buf

    def get_input_labels(self) -> list[str]:
        """Return the neural-network input labels in display order."""
        sensor_labels: list[str] = [f"S{i}" for i in range(self.sensor_count)]
        return sensor_labels + list(EXTRA_INPUT_LABELS)

    @staticmethod
    def _extra_input_count() -> int:
        return len(EXTRA_INPUT_LABELS)

    def observe_traffic_lights(self, traffic_lights: list[dict[str, object]]) -> None:
        """Update learned traffic-light inputs and compliance metrics."""
        self._light_proximity = 0.0
        self._red_light_ahead = 0.0

        nearest_light: dict[str, object] | None = None
        nearest_distance: float = float("inf")
        for light in traffic_lights:
            light_y = float(light["y"])
            crossed_line = self._previous_y >= light_y > self.y
            light_id = int(round(light_y))
            if crossed_line and light["state"] == "red" and light_id not in self._red_light_violations_by_id:
                self._red_light_violations_by_id.add(light_id)
                self._red_light_violations += 1
                # Subtract any accrued rush penalty for this light to avoid
                # double-counting: the violation penalty already covers the
                # behaviour that the rush penalty was trying to discourage.
                refund = self._red_light_rush_penalty_by_id.pop(light_id, 0.0)
                self._red_light_rush_penalty = max(0.0, self._red_light_rush_penalty - refund)

            distance_ahead = self.y - light_y
            if distance_ahead < 0:
                continue
            if distance_ahead < nearest_distance:
                nearest_distance = distance_ahead
                nearest_light = light

        if nearest_light is None or nearest_distance > TRAFFIC_LIGHT_AWARENESS_RANGE:
            return

        self._light_proximity = max(
            0.0,
            min(1.0, 1.0 - (nearest_distance / TRAFFIC_LIGHT_AWARENESS_RANGE)),
        )
        if nearest_light["state"] != "red":
            return

        self._red_light_ahead = 1.0
        light_id = int(round(float(nearest_light["y"])))
        if RED_LIGHT_STOP_ZONE_MIN <= nearest_distance <= RED_LIGHT_STOP_ZONE_MAX:
            if abs(self.speed) <= RED_LIGHT_STOP_SPEED:
                waited_frames = self._red_light_wait_frames_by_id.get(light_id, 0)
                if waited_frames < RED_LIGHT_WAIT_REWARD_CAP:
                    self._red_light_wait_frames_by_id[light_id] = waited_frames + 1
                    self._red_light_wait_frames += 1

        if 0.0 <= nearest_distance <= RED_LIGHT_RUSH_ZONE and self.max_speed > 0:
            speed_ratio = max(0.0, min(1.0, self.speed / self.max_speed))
            if speed_ratio > 0.30:
                urgency = 1.0 - (nearest_distance / RED_LIGHT_RUSH_ZONE)
                accrued = self._red_light_rush_penalty_by_id.get(light_id, 0.0)
                increment = urgency * speed_ratio
                capped_increment = min(increment, RED_LIGHT_RUSH_PER_LIGHT_CAP - accrued)
                if capped_increment > 0:
                    self._red_light_rush_penalty_by_id[light_id] = accrued + capped_increment
                    self._red_light_rush_penalty += capped_increment

    def apply_brain_outputs(self, outputs) -> None:
        """Apply a numpy array of 4 brain outputs to the car's AI controls."""
        self.ai_controls["forward"] = bool(outputs[0] > 0.5)
        self.ai_controls["left"]    = bool(outputs[1] > 0.5)
        self.ai_controls["right"]   = bool(outputs[2] > 0.5)
        self.ai_controls["reverse"] = bool(outputs[3] > 0.5)

    def get_fitness(self) -> float:
        """
        Composite fitness score for GA selection.

        Components:
          - distance_traveled (dominant): how far the car drove forward.
          - frames_alive (secondary): survival time as a tiebreaker.
          - obstacles_passed (bonus): each obstacle dodged adds a big reward
            to incentivize learning to avoid obstacles rather than crashing.
          - speed_maintenance: smooth multiplier that rewards keeping pace.
          - lane_discipline: continuous penalty for drifting off lane centre.
          - marking/edge penalties: discourage exploit riding without harsh cliffs
            for brief, normal manoeuvres.
          - lane_diversity: small additive bonus for using more than one lane.
          - zigzag_penalty: continuous penalty for excessive steering reversals.
          - traffic_light_compliance: reward controlled stopping at red lights
            and penalize rushing or running red lights.
          - Non-mover penalty: < 10 px → score 0.
        """
        if self.distance_traveled < FITNESS_MIN_PROGRESS:
            return 0.0

        score = (
            self.distance_traveled
            + self.frames_alive * self.survival_weight
            + self.obstacles_passed * self.obstacle_bonus
        )

        # Smooth speed reward: faster average progress is better, but slow
        # survival is not completely zeroed out.
        if self._speed_samples > 0 and self.max_speed > 0:
            avg_speed_ratio = max(
                0.0,
                min(1.0, (self._speed_sum / self._speed_samples) / self.max_speed),
            )
            score *= (
                FITNESS_SPEED_MULTIPLIER_BASE
                + avg_speed_ratio * FITNESS_SPEED_MULTIPLIER_RANGE
            )

        # Continuous lane-discipline penalty. Small deviations are tolerated;
        # large deviations become increasingly expensive.
        if self._lane_deviation_samples > 0:
            avg_dev = self._lane_deviation_sum / self._lane_deviation_samples
            lane_half_width = FITNESS_DEFAULT_LANE_HALF_WIDTH
            if self.road is not None and self.road.lane_count > 0:
                lane_half_width = (self.road.width / self.road.lane_count) * 0.5
            lane_tolerance = lane_half_width * FITNESS_LANE_TOLERANCE_FRACTION
            lane_divisor = max(
                6.0,
                lane_half_width * FITNESS_LANE_PENALTY_DIVISOR_FRACTION,
            )
            lane_excess = max(0.0, avg_dev - lane_tolerance)
            score -= (lane_excess * lane_excess) / lane_divisor
            center_margin = max(
                0.0,
                (lane_half_width * FITNESS_CENTER_BONUS_FRACTION) - avg_dev,
            )
            score += center_margin * FITNESS_CENTER_BONUS_SCALE

        if self._total_tracked_frames > 30:
            marking_ratio = self._on_marking_frames / self._total_tracked_frames
            marking_streak_excess = max(
                0.0, self._max_marking_streak - FITNESS_MARKING_STREAK_FREE
            )
            marking_streak_factor = min(1.0, marking_streak_excess / 35.0)
            marking_penalty = (
                max(0.0, marking_ratio - FITNESS_MARKING_RATIO_DEADBAND)
                * FITNESS_MARKING_RATIO_SCALE
                * marking_streak_factor
            )
            marking_penalty += marking_streak_excess * FITNESS_MARKING_STREAK_SCALE
            score -= marking_penalty
            exploit_ratio_excess = max(
                0.0,
                marking_ratio - FITNESS_MARKING_EXPLOIT_RATIO_THRESHOLD,
            )
            if exploit_ratio_excess > 0.0:
                score -= (
                    exploit_ratio_excess
                    * exploit_ratio_excess
                    * FITNESS_MARKING_EXPLOIT_RATIO_SCALE
                )
            exploit_streak_excess = max(
                0.0,
                self._max_marking_streak - FITNESS_MARKING_EXPLOIT_STREAK_FREE,
            )
            if exploit_streak_excess > 0.0:
                score -= (
                    exploit_streak_excess
                    * FITNESS_MARKING_EXPLOIT_STREAK_SCALE
                )

            edge_ratio = self._near_edge_frames / self._total_tracked_frames
            edge_streak_excess = max(
                0.0, self._max_edge_streak - FITNESS_EDGE_STREAK_FREE
            )
            edge_streak_factor = min(1.0, edge_streak_excess / 44.0)
            edge_penalty = (
                max(0.0, edge_ratio - FITNESS_EDGE_RATIO_DEADBAND)
                * FITNESS_EDGE_RATIO_SCALE
                * edge_streak_factor
            )
            edge_penalty += edge_streak_excess * FITNESS_EDGE_STREAK_SCALE
            score -= edge_penalty

        if len(self._lanes_visited) >= 2:
            score += (
                len(self._lanes_visited) - 1
            ) * FITNESS_LANE_BONUS_PER_EXTRA_LANE

        if self.distance_traveled > 30 and self._steer_changes > 0:
            zigzag_rate = self._steer_changes / self.distance_traveled
            score -= max(0.0, zigzag_rate - FITNESS_ZIGZAG_RATE_FREE) * FITNESS_ZIGZAG_SCALE

        if self._red_light_wait_frames > 0:
            score += self._red_light_wait_frames * RED_LIGHT_WAIT_FRAME_BONUS
        if self._red_light_rush_penalty > 0:
            score -= self._red_light_rush_penalty * RED_LIGHT_RUSH_PENALTY_SCALE
        if self._red_light_violations > 0:
            score -= self._red_light_violations * RED_LIGHT_VIOLATION_PENALTY

        return max(0.0, score)

    def _move(self) -> None:
        if self.control_type == "AI":
            fwd = self.ai_controls["forward"]
            left = self.ai_controls["left"]
            right = self.ai_controls["right"]
            rev = self.ai_controls["reverse"]
        elif self.control_type == "DUMMY":
            # Basic forward movement for NPCs — drive straight, no random lane changes
            fwd = True
            left = False
            right = False
            rev = False
        else:
            keys = pygame.key.get_pressed()
            fwd = keys[pygame.K_UP]
            left = keys[pygame.K_LEFT]
            right = keys[pygame.K_RIGHT]
            rev = keys[pygame.K_DOWN]

        if fwd: self.speed += self.acceleration
        if rev: self.speed -= self.acceleration
        
        # 2. Limit Speed
        if self.speed > self.max_speed: 
            self.speed = self.max_speed
        if self.speed < -self.max_speed / 2: 
            self.speed = -self.max_speed / 2
        
        # 3. Apply Friction (Slows down naturally)
        if self.speed > 0: 
            self.speed -= self.friction
        elif self.speed < 0: 
            self.speed += self.friction
        if abs(self.speed) < self.friction: 
            self.speed = 0
        
        # 4. Steering Logic (Only turn if the car is moving)
        if self.speed != 0:
            # If moving backwards, steering is reversed (like a real car)
            flip = 1 if self.speed > 0 else -1
            if left: self.angle += STEER_RATE * flip
            if right: self.angle -= STEER_RATE * flip
            # Clamp angle to prevent U-turns — car can only swerve, not spin
            self.angle = max(-MAX_STEER_ANGLE, min(MAX_STEER_ANGLE, self.angle))

            # Self-centering: when NOT steering, angle drifts back toward 0
            # (like a real steering wheel returning to center after a turn)
            if not left and not right and self.angle != 0:
                if abs(self.angle) < ANGLE_RETURN_RATE:
                    self.angle = 0
                elif self.angle > 0:
                    self.angle -= ANGLE_RETURN_RATE
                else:
                    self.angle += ANGLE_RETURN_RATE

        # 5. Update Position based on Angle
        # We use math.sin and cos to calculate the X and Y components of movement
        self.x -= math.sin(self.angle) * self.speed
        self.y -= math.cos(self.angle) * self.speed

    def save_brain(self, path: str, best_fitness: float | None = None,
                   best_generalization: float | None = None) -> None:
        """Save the PyTorch model weights plus optional score metadata."""
        if not hasattr(self, 'brain'):
            return
        save_brain_checkpoint(
            path,
            self.brain.state_dict(),
            best_fitness=best_fitness,
            best_generalization=best_generalization,
        )

    def load_brain(self, path: str):
        """Load the PyTorch model weights from a file.

        Gracefully handles architecture mismatches (e.g. user changed
        SENSOR_COUNT or NETWORK_ARCH after saving) by logging a warning
        and keeping the current random weights instead of crashing.
        """
        if not hasattr(self, 'brain'):
            return None
        try:
            checkpoint = load_brain_checkpoint(path)
            self.brain.load_state_dict(checkpoint.state_dict)
            self.brain.eval()
            return checkpoint
        except RuntimeError as e:
            print(f"[WARNING] Could not load brain from '{path}' (architecture mismatch). "
                  f"Starting with fresh random weights.\n  Detail: {e}")
            return None

    def mutate_brain(self, mutation_rate=0.1):
        """Mutate the PyTorch model weights for genetic algorithm evolution."""
        if not hasattr(self, 'brain'):
            return
        with torch.no_grad():
            for param in self.brain.parameters():
                noise = torch.randn_like(param) * mutation_rate
                param.add_(noise)

    def draw(self, screen: "pygame.Surface", offset: float,
             is_best: bool = False) -> None:
        # Draw sensor rays for the best AI car
        if self.control_type == "AI" and is_best:
            self.sensor.draw(screen, offset)

        # Pick the correct sprite
        if self.damaged:
            car_surface = self._sprite_cache["damaged"]
        elif self.control_type == "DUMMY":
            car_surface = self._sprite_cache.get(self._dummy_sprite_key,
                                                  self._sprite_cache["dummy"])
        elif is_best:
            car_surface = self._sprite_cache["ai_best"]
        else:
            car_surface = self._sprite_cache["ai"]

        # Best car and DUMMY are fully visible; swarm cars are faint ghosts
        alpha = 255 if (is_best or self.control_type == "DUMMY" or self.damaged) else 30

        # Rotate the sprite and blit
        rotated_car = pygame.transform.rotate(car_surface, math.degrees(self.angle))
        rotated_car.set_alpha(alpha)
        new_rect = rotated_car.get_rect(center=(self.x, self.y + offset))
        screen.blit(rotated_car, new_rect.topleft)

    def _create_polygon(self) -> list[tuple[float, float]]:
        points = []
        rad = math.hypot(self.width, self.height) / 2
        alpha = math.atan2(self.width, self.height)
        
        # Calculate the 4 corners based on the car's center and angle
        points.append((
            self.x - math.sin(self.angle - alpha) * rad,
            self.y - math.cos(self.angle - alpha) * rad
        ))
        points.append((
            self.x - math.sin(self.angle + alpha) * rad,
            self.y - math.cos(self.angle + alpha) * rad
        ))
        points.append((
            self.x - math.sin(self.angle + math.pi - alpha) * rad,
            self.y - math.cos(self.angle + math.pi - alpha) * rad
        ))
        points.append((
            self.x - math.sin(self.angle + math.pi + alpha) * rad,
            self.y - math.cos(self.angle + math.pi + alpha) * rad
        ))
        return points

    def _assess_damage_borders(self, road_borders: list) -> bool:
        """Check only road borders for collision (fast path)."""
        for border in road_borders:
            if self._polygons_intersect(self.polygon, border):
                return True
        return False

    def _polygons_intersect(self, poly1: list[tuple[float, float]],
                            poly2: list[tuple[float, float]]) -> bool:
        """Return True if poly1 and poly2 overlap.
 
        Three cases are handled:
          1. Edge crossing  — a standard edge-vs-edge intersection test catches
             all partial overlaps and most full overlaps.
          2. poly2 fully inside poly1 — no edges cross, but poly2[0] is inside poly1.
          3. poly1 fully inside poly2 — no edges cross, but poly1[0] is inside poly2.
        Cases 2 and 3 are caught by the point-in-polygon tests below.
        """
        # Case 1: edge crossing
        for i in range(len(poly1)):
            for j in range(len(poly2)):
                touch = self._get_intersection(
                    poly1[i],
                    poly1[(i + 1) % len(poly1)],
                    poly2[j],
                    poly2[(j + 1) % len(poly2)]
                )
                if touch:
                    return True
        # Case 2 & 3: one polygon is entirely inside the other
        if self._point_in_polygon(poly1[0], poly2):
            return True
        if self._point_in_polygon(poly2[0], poly1):
            return True
        return False
    
    @staticmethod
    def _point_in_polygon(point, polygon) -> bool:
        """Ray-casting point-in-polygon test.
 
        Casts a horizontal ray from `point` to +infinity and counts how many
        edges of `polygon` it crosses.  An odd count means the point is inside.
        Works correctly for any simple (non-self-intersecting) polygon.
        """
        px, py = point
        inside = False
        n = len(polygon)
        j = n - 1
        for i in range(n):
            xi, yi = polygon[i]
            xj, yj = polygon[j]
            # Check whether the horizontal ray from (px, py) crosses edge i→j
            if ((yi > py) != (yj > py)) and \
               (px < (xj - xi) * (py - yi) / (yj - yi) + xi):
                inside = not inside
            j = i
        return inside

    def _get_intersection(self, A: tuple[float, float], B: tuple[float, float],
                          C: tuple[float, float], D: tuple[float, float]
                          ) -> dict[str, float] | None:
        # Standard Line Intersection Formula
        t_top = (D[0] - C[0]) * (A[1] - C[1]) - (D[1] - C[1]) * (A[0] - C[0])
        u_top = (C[1] - A[1]) * (A[0] - B[0]) - (C[0] - A[0]) * (A[1] - B[1])
        bottom = (D[1] - C[1]) * (B[0] - A[0]) - (D[0] - C[0]) * (B[1] - A[1])

        if bottom != 0:
            t = t_top / bottom
            u = u_top / bottom
            if 0 <= t <= 1 and 0 <= u <= 1:
                return {"x": A[0] + (B[0] - A[0]) * t, "y": A[1] + (B[1] - A[1]) * t, "offset": t}
        return None
