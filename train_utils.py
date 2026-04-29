"""
Train utilities — shared GA helpers used by both main.py and auto_train.py.

Keeping these here removes the DRY violation where both files previously
defined their own copy of copy_brain.

Also houses the advanced GA helpers (tournament selection, adaptive mutation,
diversity injection) so the visual sim gets the same quality GA as the
headless trainer.
"""

import copy
import random

from car import Car


def copy_brain(src: Car, dst: Car) -> None:
    """Deep-copy the brain weights from src into dst (no mutation)."""
    dst.brain.load_state_dict(copy.deepcopy(src.brain.state_dict()))


# ── Advanced GA helpers ───────────────────────────────────────────────────

def tournament_select(cars: list[Car], k: int = 4,
                      rng: random.Random | None = None) -> Car:
    """Pick k random cars, return the fittest.  Maintains diversity better
    than simple top-k truncation because weaker individuals still have a
    chance of being selected."""
    rand: random.Random = rng or random
    contestants = rand.sample(cars, min(k, len(cars)))
    return max(contestants, key=lambda c: c.get_fitness())


def get_mutation_rate(gen: int, stale: int, base: float) -> float:
    """Decaying mutation rate with stale-recovery.

    Starts high for exploration, decays for exploitation.
    If stale, ramp mutation back up to escape local optima.
    """
    # Decay: base → 0.02 over ~350 generations (slower decay keeps exploration)
    decay = max(0.02, base * (0.975 ** (gen / 3)))

    # Stale recovery: progressively stronger
    if stale > 45:
        decay = min(0.18, decay * 2.0)
    elif stale > 30:
        decay = min(0.14, decay * 1.6)
    elif stale > 18:
        decay = min(0.10, decay * 1.3)

    return decay


def get_inject_random_pct(stale: int) -> float:
    """When stale, inject a fraction of fully random brains to escape local optima."""
    if stale > 45:
        return 0.18   # gentler than before to avoid catastrophic forgetting
    elif stale > 30:
        return 0.10
    elif stale > 18:
        return 0.05   # 5% random brains — gentle diversity
    return 0.0
