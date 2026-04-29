"""
Shared AI population helpers used by both the visual simulation and trainer.

Keeping population creation, brain seeding, inference, and reproduction in one
module prevents the two execution modes from drifting into different systems.
"""

from __future__ import annotations

import random

import torch

from car import Car
from config import SimConfig
from road import Road
from train_utils import copy_brain, tournament_select


def make_ai_car(cfg: SimConfig, road: Road, lane: int | None = None,
                rng: random.Random | None = None) -> Car:
    """Create a single AI car using the project's shared defaults."""
    rand: random.Random = rng or random
    start_y: float = cfg.HEIGHT * 0.7
    spawn_lane: int = lane if lane is not None else rand.randint(0, road.lane_count - 1)
    lane_center: float = road.get_lane_center(spawn_lane, start_y)
    return Car(
        lane_center,
        start_y,
        40,
        70,
        "AI",
        sensor_count=cfg.SENSOR_COUNT,
        sensor_length=cfg.SENSOR_LENGTH,
        max_speed=cfg.CAR_MAX_SPEED,
        network_arch=cfg.NETWORK_ARCH,
        road=road,
        survival_weight=cfg.SURVIVAL_WEIGHT,
        obstacle_bonus=cfg.OBSTACLE_BONUS,
        stall_frames_1=cfg.STALL_FRAMES_1,
        stall_dist_1=cfg.STALL_DIST_1,
        stall_frames_2=cfg.STALL_FRAMES_2,
        stall_dist_2=cfg.STALL_DIST_2,
    )


def spawn_ai_population(cfg: SimConfig, road: Road,
                        lane: int | None = None,
                        rng: random.Random | None = None) -> tuple[list[Car], int]:
    """Spawn a generation of AI cars in a single shared lane."""
    rand: random.Random = rng or random
    spawn_lane: int = lane if lane is not None else rand.randint(0, road.lane_count - 1)
    cars: list[Car] = [make_ai_car(cfg, road, lane=spawn_lane, rng=rng) for _ in range(cfg.N)]
    return cars, spawn_lane


def seed_population_from_brain(cars: list[Car], brain_path: str,
                               mutation_rate: float) -> None:
    """Load a saved brain into the population and mutate the non-elite copies."""
    if not cars:
        return

    cars[0].load_brain(brain_path)
    for car in cars[1:]:
        car.load_brain(brain_path)
        car.mutate_brain(mutation_rate=mutation_rate)


def rank_population(cars: list[Car]) -> list[Car]:
    """Return cars sorted from highest to lowest fitness."""
    if not cars:
        raise ValueError("Cannot rank an empty population.")
    return sorted(cars, key=lambda car: car.get_fitness(), reverse=True)


def run_ai_brains(cars: list[Car]) -> None:
    """Run brain inference for all alive AI cars."""
    alive_ai: list[Car] = [
        car for car in cars
        if car.control_type == "AI" and not car.damaged and hasattr(car, "brain")
    ]
    if not alive_ai:
        return

    from torch.func import stack_module_state, functional_call, vmap

    with torch.no_grad():
        inputs: torch.Tensor = torch.stack([car.get_sensor_tensor() for car in alive_ai])
        models = [car.brain for car in alive_ai]
        params, buffers = stack_module_state(models)
        
        def fmodel(p, b, x):
            return functional_call(models[0], (p, b), (x.unsqueeze(0),)).squeeze(0)
            
        batched_outputs = vmap(fmodel)(params, buffers, inputs).numpy()
        
        for index, car in enumerate(alive_ai):
            car.apply_brain_outputs(batched_outputs[index])


def build_next_generation(ranked_cars: list[Car], cfg: SimConfig, road: Road,
                          mutation_rate: float,
                          inject_random_pct: float = 0.0,
                          rng: random.Random | None = None) -> tuple[list[Car], int]:
    """Create the next generation from an already-ranked population.

    Reproduction uses pure mutation + elitism (no crossover).  Each child is
    cloned from a single tournament-selected parent and then mutated.  This
    avoids the *permutation symmetry* problem inherent in weight-level
    crossover on standard MLPs, where hidden units in two parents have no
    a-priori correspondence.
    """
    if not ranked_cars:
        raise ValueError("Cannot build the next generation from an empty population.")

    top_k: int = min(cfg.top_k, len(ranked_cars))
    parents: list[Car] = ranked_cars[:top_k]
    new_cars, spawn_lane = spawn_ai_population(cfg, road, rng=rng)

    elite_count: int = min(3, len(parents), len(new_cars))
    for index in range(elite_count):
        copy_brain(parents[index], new_cars[index])

    lightly_mutated_end: int = min(top_k, len(new_cars))
    for index in range(elite_count, lightly_mutated_end):
        copy_brain(parents[index], new_cars[index])
        new_cars[index].mutate_brain(mutation_rate=mutation_rate * 0.3)

    random_slots: int = max(0, len(new_cars) - top_k)
    n_random: int = min(int(cfg.N * inject_random_pct), random_slots)
    random_end: int = min(top_k + n_random, len(new_cars))

    parent_pool_size: int = min(len(ranked_cars), max(top_k * 3, 30))
    parent_pool: list[Car] = ranked_cars[:parent_pool_size]
    for index in range(random_end, len(new_cars)):
        parent: Car = tournament_select(parent_pool, rng=rng)
        copy_brain(parent, new_cars[index])
        new_cars[index].mutate_brain(mutation_rate=mutation_rate)

    return new_cars, spawn_lane
