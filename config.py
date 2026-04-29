"""
Configuration dataclass — replaces the fragile tuple-based config.

All simulation parameters are stored in a typed SimConfig dataclass.
Load from sim_config.json with SimConfig.from_json(), or use defaults.
"""

import os
import json
from dataclasses import dataclass, field


@dataclass
class SimConfig:
    """All simulation parameters in one place, with type safety and defaults."""

    N: int = 100
    MUTATION_RATE: float = 0.15
    SELECTION_PERCENT: float = 0.15
    GENERATION_LIMIT: int = 0
    NETWORK_ARCH: str = "11,16,12,4"
    OBSTACLE_FREQ: float = 0.01
    SENSOR_COUNT: int = 7
    SENSOR_LENGTH: int = 200
    CAR_MAX_SPEED: float = 5.0
    TRAFFIC_SPEED_MIN: float = 2.0
    TRAFFIC_SPEED_MAX: float = 4.0
    MAP_TYPE: str = "straight"

    # --- Fitness tuning weights ---
    # SURVIVAL_WEIGHT: multiplier on frames_alive in the base fitness score.
    #   Higher → longer survival rewarded more relative to distance.
    SURVIVAL_WEIGHT: float = 0.1
    # OBSTACLE_BONUS: flat score added per obstacle successfully passed.
    #   Higher → stronger incentive to dodge rather than crash.
    OBSTACLE_BONUS: float = 80.0
 
    # --- Traffic cap ---
    # Maximum number of NPC traffic cars active at once in the visual simulation.
    # Increase for denser traffic; decrease on low-end hardware.
    MAX_TRAFFIC: int = 6
 
    # --- Stall-detection thresholds ---
    # Phase 1: kill any car that hasn't moved STALL_DIST_1 px after STALL_FRAMES_1 frames.
    #   Catches non-starters (random brains that never fire "forward").
    STALL_FRAMES_1: int = 60
    STALL_DIST_1: float = 5.0
    # Phase 2: kill any car that hasn't moved STALL_DIST_2 px after STALL_FRAMES_2 frames.
    #   Catches slow-movers that crept a few pixels then stopped.
    STALL_FRAMES_2: int = 200
    STALL_DIST_2: float = 30.0
 
    # --- Traffic-light spacing ---
    # Pixel gap between successive traffic lights along the road.
    # At CAR_MAX_SPEED=5 and TARGET_FPS=45, 1200 px ≈ 5-6 seconds between lights.
    LIGHT_SPACING: int = 1200

    # --- Visual simulation constants (previously hard-coded in main.py) ---
    # Frames per traffic-light state before toggling green/red.
    TRAFFIC_LIGHT_CYCLE: int = 180
    # Maximum number of obstacles active at once in the visual simulation.
    MAX_OBSTACLES: int = 10
    # Frames before force-advancing to next generation (kills idle stragglers).
    GEN_TIMEOUT_FRAMES: int = 900

    # --- Derived / runtime constants (not saved to JSON) ---
    WIDTH: int = field(default=500, repr=False)
    HEIGHT: int = field(default=800, repr=False)

    def __post_init__(self):
        """Validate and sanitize after construction."""
        if self.MAP_TYPE != "straight":
            print(f"[CONFIG] Unsupported MAP_TYPE '{self.MAP_TYPE}', using 'straight'.")
            self.MAP_TYPE = "straight"
        self.N = max(1, int(self.N))
        self.SENSOR_COUNT = max(2, int(self.SENSOR_COUNT))
        self.SELECTION_PERCENT = max(0.01, min(1.0, float(self.SELECTION_PERCENT)))
        self.SURVIVAL_WEIGHT = max(0.0, float(self.SURVIVAL_WEIGHT))
        self.OBSTACLE_BONUS = max(0.0, float(self.OBSTACLE_BONUS))
        self.MAX_TRAFFIC = max(1, int(self.MAX_TRAFFIC))
        self.STALL_FRAMES_1 = max(1, int(self.STALL_FRAMES_1))
        self.STALL_DIST_1 = max(0.0, float(self.STALL_DIST_1))
        self.STALL_FRAMES_2 = max(1, int(self.STALL_FRAMES_2))
        self.STALL_DIST_2 = max(0.0, float(self.STALL_DIST_2))
        self.LIGHT_SPACING = max(100, int(self.LIGHT_SPACING))
        self.TRAFFIC_LIGHT_CYCLE = max(1, int(self.TRAFFIC_LIGHT_CYCLE))
        self.MAX_OBSTACLES = max(1, int(self.MAX_OBSTACLES))
        self.GEN_TIMEOUT_FRAMES = max(60, int(self.GEN_TIMEOUT_FRAMES))

    @property
    def top_k(self) -> int:
        """Number of parents selected each generation."""
        return min(self.N, max(2, int(self.N * self.SELECTION_PERCENT)))

    # ---- Serialization ----

    _SAVED_KEYS = (
        "N", "MUTATION_RATE", "SELECTION_PERCENT", "GENERATION_LIMIT",
        "NETWORK_ARCH", "OBSTACLE_FREQ", "SENSOR_COUNT", "SENSOR_LENGTH",
        "CAR_MAX_SPEED", "TRAFFIC_SPEED_MIN", "TRAFFIC_SPEED_MAX",
        "MAP_TYPE", "SURVIVAL_WEIGHT", "OBSTACLE_BONUS", "MAX_TRAFFIC",
        "STALL_FRAMES_1", "STALL_DIST_1", "STALL_FRAMES_2", "STALL_DIST_2",
        "LIGHT_SPACING", "TRAFFIC_LIGHT_CYCLE", "MAX_OBSTACLES",
        "GEN_TIMEOUT_FRAMES",
    )

    def to_dict(self) -> dict:
        """Return only the keys that should be saved to JSON."""
        return {k: getattr(self, k) for k in self._SAVED_KEYS}

    @classmethod
    def from_json(cls, path: str = "sim_config.json") -> "SimConfig":
        """Load config from JSON, falling back to defaults for missing keys."""
        defaults = cls()
        if not os.path.exists(path):
            print("[CONFIG] No sim_config.json found, using defaults. Run gui.py to configure.")
            return defaults
        try:
            with open(path) as f:
                loaded = json.load(f)
            kwargs = {}
            for key in cls._SAVED_KEYS:
                if key in loaded:
                    # Cast to the same type as the default
                    default_val = getattr(defaults, key)
                    kwargs[key] = type(default_val)(loaded[key])
            cfg = cls(**kwargs)
            print(f"[CONFIG] Loaded sim_config.json: {cfg.to_dict()}")
            return cfg
        except Exception as e:
            print(f"[CONFIG] Error reading sim_config.json, using defaults: {e}")
            return defaults
