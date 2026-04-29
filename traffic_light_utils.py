"""
Shared traffic-light behaviour for both the visual sim and headless trainer.

Traffic lights affect NPC traffic only. AI cars must react indirectly to the
world state rather than having their speed hard-coded by the simulator.
"""

from __future__ import annotations

import random

from car import Car
from config import SimConfig


def update_traffic_lights(traffic_lights: list[dict], ref_y: float,
                          traffic: list[Car], cfg: SimConfig,
                          rng: random.Random | None = None) -> None:
    """Spawn, cycle, and apply traffic lights to NPC traffic cars."""
    rand = rng or random
    spacing = cfg.LIGHT_SPACING
    y_min = ref_y - 2500
    y_max = ref_y + 800

    traffic_lights[:] = [light for light in traffic_lights if y_min <= light["y"] <= y_max]

    furthest = min((light["y"] for light in traffic_lights), default=ref_y)
    next_y = furthest - spacing
    while next_y >= y_min:
        traffic_lights.append(
            {
                "y": next_y,
                "state": rand.choice(["green", "red"]),
                "timer": rand.randint(0, cfg.TRAFFIC_LIGHT_CYCLE),
            }
        )
        next_y -= spacing

    for light in traffic_lights:
        light["timer"] += 1
        if light["timer"] > cfg.TRAFFIC_LIGHT_CYCLE:
            light["timer"] = 0
            light["state"] = "green" if light["state"] == "red" else "red"

    for npc in traffic:
        for light in traffic_lights:
            if abs(npc.y - light["y"]) >= 30:
                continue
            if light["state"] == "red":
                npc.speed = min(npc.speed, 0.5)
            else:
                npc.speed = min(npc.speed + npc.acceleration, npc.max_speed)
