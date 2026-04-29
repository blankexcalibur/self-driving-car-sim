"""
Headless Auto-Trainer v4 - Bootstrapped curriculum with progressive difficulty.

Curriculum phases (traffic lights active in all phases):
  - Phase 0 (gen 1-20): NO obstacles or traffic. Learn forward driving, lane
    centering, and traffic-light compliance on an open road.
  - Phase 1 (gen 21-110): Sparse widely-spaced single-lane obstacles.
    First obstacle is 600px ahead - plenty of reaction time.
  - Phase 2 (gen 111-240): Denser obstacles, some double-blocks, slow NPC traffic.
  - Phase 3 (gen 241+): Dense random world - full generalization test.

Reproducibility:
  Pass --seed <int> to make training deterministic.  This seeds Python's
  random, PyTorch, and the per-world RNGs so that the exact same result
  can be reproduced for a given seed + hardware combination.

Usage:
    python auto_train.py                    # 300 generations (default)
    python auto_train.py --gens 500
    python auto_train.py --gens 500 --pop 200
    python auto_train.py --seed 42          # deterministic run
    python auto_train.py --fresh            # ignore saved brain, start from scratch
"""

import os
import csv
import random
import time
import argparse

import torch

# Pygame needs to be initialised even headlessly (Car uses pygame.Surface)
os.environ["SDL_VIDEODRIVER"] = "dummy"   # no real window
import pygame
pygame.init()
pygame.display.set_mode((1, 1))           # tiny hidden surface

from checkpoint_utils import load_brain_checkpoint
from config import SimConfig
from population_utils import (build_next_generation, rank_population,
                              run_ai_brains,
                              seed_population_from_brain,
                              spawn_ai_population)
from road import Road
from simulation_world import CurriculumWorld, obstacle_width
from train_utils import get_mutation_rate, get_inject_random_pct

BRAIN_PATH = "best_brain.pth"


# -- One generation ---------------------------------------------------------

def run_generation(cars: list, road: Road, cfg: SimConfig,
                   phase: int, max_ticks: int = 800,
                   rng: random.Random | None = None) -> None:
    """Simulate one full generation with pre-placed challenges."""
    start_y: float = cfg.HEIGHT * 0.7
    world = CurriculumWorld(road, cfg, phase, start_y, rng=rng or random.Random())

    for _ in range(max_ticks):
        # Update alive cars
        alive_count: int = 0
        for car in cars:
            if car.damaged:
                continue
            car.update(road.borders, world.traffic, world.obstacles)
            if not car.damaged:
                alive_count += 1

        if alive_count == 0:
            break

        leader_y: float = min((c.y for c in cars if not c.damaged), default=start_y)
        world.step(leader_y, cars)

        # Brain inference
        run_ai_brains(cars)

# -- Main training loop ----------------------------------------------------

def get_phase(gen: int) -> int:
    """Curriculum phase based on generation number.

    Traffic lights are active in ALL phases and visible to the AI network.

    Phase 0: Open road with traffic lights - learn forward driving,
             lane centering, and basic light compliance.
    Phase 1: Sparse obstacles - learn to dodge single-lane blockers.
    Phase 2: Denser obstacles + slow NPC traffic - complex decisions.
    Phase 3: Full random world - generalize to dense, varied scenarios.
    """
    if gen <= 20:
        return 0    # open road + lights - learn driving & lane centering
    elif gen <= 110:
        return 1    # sparse obstacles - learn basic lane changing
    elif gen <= 240:
        return 2    # obstacles + slow traffic - learn awareness
    else:
        return 3    # full random world - generalize


# get_mutation_rate and get_inject_random_pct are now imported from train_utils


def train(num_gens: int, pop: int | None = None, fresh: bool = False,
          no_curriculum: bool = False, seed: int | None = None) -> None:
    # -- Deterministic seeding ----------------------------------------
    if seed is not None:
        random.seed(seed)
        torch.manual_seed(seed)
        print(f"[SEED] random & torch seeded with {seed}")
    rng = random.Random(seed)   # explicit RNG for world / population

    cfg = SimConfig.from_json()
    if pop is not None:
        cfg.N = max(10, pop)

    # Default to 100 if config has less - balances exploration vs. CPU load
    # (150 was too aggressive for 2-core i3 CPUs with 8 GB RAM)
    if cfg.N < 100 and pop is None:
        cfg.N = 100

    road = Road(cfg.WIDTH // 2, cfg.WIDTH * 0.9, map_type=cfg.MAP_TYPE)

    # Initial population - all in one random lane
    cars, _ = spawn_ai_population(cfg, road, rng=rng)
    best_ever = float("-inf")
    best_generalization = float("-inf")
    checkpoint_autosave_enabled = True
    checkpoint_warning_shown = False

    # Load existing brain if available (unless --fresh)
    if not fresh and os.path.exists(BRAIN_PATH):
        print(f"[TRAIN] Loading existing brain from {BRAIN_PATH}")
        checkpoint = load_brain_checkpoint(BRAIN_PATH)
        seed_population_from_brain(cars, BRAIN_PATH, cfg.MUTATION_RATE)
        if checkpoint.managed:
            best_ever = (
                checkpoint.best_fitness
                if checkpoint.best_fitness is not None else float("-inf")
            )
            best_generalization = (
                checkpoint.best_generalization
                if checkpoint.best_generalization is not None else float("-inf")
            )
        else:
            checkpoint_autosave_enabled = False
            print(
                "[TRAIN] Loaded a legacy checkpoint with no saved fitness metadata. "
                "Automatic overwrite is disabled to avoid clobbering it. "
                "Use --fresh to start a new managed checkpoint."
            )
    elif fresh:
        print("[TRAIN] Fresh start - ignoring saved brain")

    best_phase = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}  # best per phase
    stale_count = 0
    prev_phase = 0
    gen_history: list[dict] = []   # per-generation stats for CSV export
    start_time = time.time()
    checkpoint_written = False

    print(f"\n{'='*70}")
    print("  HEADLESS AUTO-TRAINER v4 (Bootstrapped Curriculum)")
    print(f"  Population: {cfg.N} | Generations: {num_gens}")
    print(f"  Architecture: {cfg.NETWORK_ARCH}")
    print(f"  Sensors: {cfg.SENSOR_COUNT} x {cfg.SENSOR_LENGTH}px")
    print(f"  Obstacle width: {obstacle_width()}px (lane ~{road.width/road.lane_count:.0f}px)")
    print("  Phase 0 (gen 1-20):    open road + lights -> learn driving")
    print("  Phase 1 (gen 21-110):  sparse obstacles -> basic lane changes")
    print("  Phase 2 (gen 111-240): obstacles + traffic -> complex dodging")
    print("  Phase 3 (gen 241+):    full random world -> generalize")
    print(f"{'='*70}\n")

    for gen in range(1, num_gens + 1):
        gen_start = time.time()

        phase = 3 if no_curriculum else get_phase(gen)

        # Reset stale counter on phase transitions so harder phases
        # don't immediately trigger diversity injection
        if phase != prev_phase:
            stale_count = 0
            prev_phase = phase

        mut_rate = get_mutation_rate(gen, stale_count, cfg.MUTATION_RATE)
        inject_pct = get_inject_random_pct(stale_count)

        # Tick limit varies by phase
        if phase == 0:
            max_ticks = 600
        elif phase == 1:
            max_ticks = 1000
        elif phase == 2:
            max_ticks = 1300
        else:
            max_ticks = 1800

        # Run the generation
        run_generation(cars, road, cfg, phase=phase, max_ticks=max_ticks, rng=rng)

        # Find the best car
        ranked_cars = rank_population(cars)
        best = ranked_cars[0]
        fit = best.get_fitness()
        dist = best.distance_traveled
        frames = best.frames_alive
        obs = best.obstacles_passed

        # Population stats for monitoring
        fits = [c.get_fitness() for c in cars]
        avg_fit = sum(fits) / len(fits) if fits else 0
        alive_at_end = sum(1 for c in cars if not c.damaged)

        elapsed = time.time() - gen_start

        # Track improvement per-phase (each phase has its own "best")
        # This prevents a Phase 1 high score from making Phase 2 permanently
        # "stale" even though the brain IS improving at the harder task.
        improved = ""
        phase_improved = False
        if fit > best_phase[phase]:
            best_phase[phase] = fit
            phase_improved = True

        # Hard-phase generalization score (prioritise robust driving in phases 2-3).
        # This avoids a phase-1 specialist dominating final saved brain quality.
        generalization_score = 0.0
        if phase >= 2:
            generalization_score = fit + dist * 0.25 + obs * 140.0

        def save_training_checkpoint(label: str, fallback_label: str) -> str:
            nonlocal checkpoint_warning_shown, checkpoint_written
            if checkpoint_autosave_enabled:
                best.save_brain(
                    BRAIN_PATH,
                    best_fitness=best_ever if best_ever != float("-inf") else None,
                    best_generalization=(
                        best_generalization
                        if best_generalization != float("-inf") else None
                    ),
                )
                checkpoint_written = True
                return label
            if not checkpoint_warning_shown:
                print(
                    "[TRAIN] A save-worthy model was found, but automatic overwrite is "
                    "disabled because the loaded checkpoint is legacy. Use --fresh "
                    "to create a managed checkpoint."
                )
                checkpoint_warning_shown = True
            return fallback_label

        # Save brain only when we beat persisted global or generalization metrics.
        if fit > best_ever:
            best_ever = fit
            improved = f" * {save_training_checkpoint('SAVED!', 'SESSION-BEST!')}"
            stale_count = 0
        elif phase >= 2 and generalization_score > best_generalization:
            best_generalization = generalization_score
            improved = f" * {save_training_checkpoint('GEN-SAVE!', 'SESSION-GEN-BEST!')}"
            stale_count = 0
        elif phase_improved:
            # New phase record but not a better deployment checkpoint.
            improved = f" * P{phase} best!"
            stale_count = 0
        else:
            stale_count += 1

        # Progress bar
        pct = gen / num_gens * 100
        bar_len = 25
        filled = int(bar_len * gen / num_gens)
        bar = "#" * filled + "-" * (bar_len - filled)

        phase_tag = f"P{phase}"
        inject_tag = f" +{inject_pct*100:.0f}%rnd" if inject_pct > 0 else ""
        # Record stats for CSV export
        gen_history.append({
            "generation": gen, "phase": phase,
            "best_fitness": round(fit, 2), "avg_fitness": round(avg_fit, 2),
            "best_distance": round(dist, 2), "best_obstacles": obs,
        })

        print(
            f"Gen {gen:4d}/{num_gens} [{bar}] {pct:5.1f}% {phase_tag} | "
            f"Fit: {fit:7.1f} (avg {avg_fit:6.1f}) | Dist: {dist:6.1f} | "
            f"Obs: {obs:2d} | alive: {alive_at_end:3d} | mut: {mut_rate:.3f}{inject_tag} | "
            f"{elapsed:.1f}s | P{phase}-best: {best_phase[phase]:.1f}{improved}"
        )

        # Phase transition announcements
        if gen == 20:
            print("\n  -> PHASE 1: Introducing sparse obstacles (first at 600px ahead)\n")
        if gen == 110:
            print("\n  -> PHASE 2: Adding traffic cars + denser obstacles\n")
        if gen == 240:
            print("\n  -> PHASE 3: Full random world - generalization\n")

        # Evolve next generation
        if gen < num_gens:
            cars, _ = build_next_generation(
                ranked_cars,
                cfg,
                road,
                mutation_rate=mut_rate,
                inject_random_pct=inject_pct,
                rng=rng,
            )

    total_time = time.time() - start_time
    print(f"\n{'='*70}")
    print(f"  TRAINING COMPLETE")
    print(f"  Generations: {num_gens} in {total_time:.1f}s "
          f"({total_time/num_gens:.2f}s/gen)")
    print(f"  Best fitness per phase: {best_phase}")
    print(f"  Best fitness overall: {best_ever:.1f}")
    print(f"  Best generalization score (P2+): {best_generalization:.1f}")
    if checkpoint_written:
        print(f"  Managed checkpoint saved to: {BRAIN_PATH}")
    elif not checkpoint_autosave_enabled:
        print("  Managed checkpoint not written because the loaded checkpoint is legacy.")
    else:
        print("  No new managed checkpoint was written this run.")
    print("\n  -> Run 'python main.py' to watch it drive!")
    print(f"{'='*70}\n")

    # -- Export CSV ---------------------------------------------------
    csv_path = "training_history.csv"
    try:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["generation", "phase", "best_fitness",
                               "avg_fitness", "best_distance", "best_obstacles"])
            writer.writeheader()
            writer.writerows(gen_history)
        print(f"[INFO] Training history exported to {csv_path} "
              f"({len(gen_history)} generations)")
    except Exception as e:
        print(f"[WARN] Could not export training CSV: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Headless auto-trainer for self-driving car (v4 - bootstrapped curriculum)")
    parser.add_argument("--gens", type=int, default=300,
                        help="Number of generations (default: 300)")
    parser.add_argument("--pop", type=int, default=None,
                        help="Population size (default: 150)")
    parser.add_argument("--fresh", action="store_true",
                        help="Ignore saved brain, start from random weights")
    parser.add_argument("--no-curriculum", action="store_true",
                        help="Skip curriculum - phase 3 from gen 1 (for ablation)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducible runs")
    args = parser.parse_args()
    train(args.gens, args.pop, args.fresh, args.no_curriculum, args.seed)
