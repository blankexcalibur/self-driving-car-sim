# Self-Driving Car Simulation

A 2-D self-driving car simulation built with **Python**, **Pygame**, and **PyTorch**.  
Cars learn to navigate roads using a **genetic algorithm** that evolves neural-network "brains" over successive generations.

---

## Table of Contents

1. [Overview](#overview)  
2. [Features](#features)  
3. [Architecture](#architecture)  
4. [File Structure](#file-structure)  
5. [Requirements](#requirements)  
6. [Installation](#installation)  
7. [Usage](#usage)  
8. [Configuration](#configuration)  
9. [Controls](#controls)  
10. [How It Works](#how-it-works)  
11. [Testing](#testing)  
12. [Known Limitations](#known-limitations)  

---

## Overview

The simulation spawns a configurable population of AI cars on a **straight** multi-lane road. Each car is equipped with ray-cast sensors that detect road borders and traffic. A compact fully connected neural network (MLP) maps sensor readings to four driving controls: *forward, left, right, reverse*.

After every car in a generation crashes, a **genetic algorithm** selects the fittest individuals, applies mutation to their neural-network weights, and starts the next generation — progressively producing better drivers.

---

## Features

| Category | Details |
|---|---|
| **Neuroevolution** | Genetic algorithm with configurable population size, selection %, tournament selection, and adaptive mutation rate |
| **Neural Network** | PyTorch MLP with user-defined architecture (default `11,16,12,4`) |
| **Sensor System** | Configurable ray-cast sensors (count, length, spread) detecting borders and traffic polygons |
| **Road Layout** | Straight multi-lane road tuned for consistent training and evaluation |
| **Traffic** | NPC cars with forward-driving AI, simple collision avoidance, and traffic-light obedience |
| **Dynamic Obstacles** | Spawned ahead of the camera at a configurable frequency |
| **Traffic Lights** | Automatically placed along the road; cycle between red/green on a timer |
| **Fitness Function** | Composite score: forward distance + survival time + obstacle bonus + lane discipline + traffic-light compliance |
| **HUD Panels** | Three-column layout: left panel (radar minimap + training progress with live bars), right panel (large neural network graph with live activations + dashboard with control indicators) |
| **Brain Persistence** | Save / load the best brain to `best_brain.pth` for continued training |
| **GUI Launcher** | Tkinter interface (`gui.py`) for configuring all parameters before launch |
| **Test Suite** | 88 unit tests covering geometry, fitness, GA, reproducibility, visualizer state, config, brain mismatch, obstacle detection, and edge cases |
| **Stall Detection** | Two-phase stall timeout kills non-starters and slow-movers; generation timeout force-advances after ~20 s |
| **Visuals** | Procedural Lamborghini-style AI sprites, sedan traffic sprites, three-column HUD with real-time neural network graph, radar minimap, and training dashboard |

---

## Architecture

```
┌──────────┐   sensor readings   ┌────────────┐   controls   ┌──────────┐
│  Sensor   │ ────────────────▶ │ TorchBrain  │ ──────────▶ │   Car    │
│ (ray-cast)│                    │   (MLP)    │              │ (physics)│
└──────────┘                     └────────────┘              └──────────┘
       ▲                                                         │
       │  road borders, traffic polygons                         │
       └─────────────────────────────────────────────────────────┘
                            collision / damage

┌────────────────────────────────────────────────────────────────────────┐
│                         Simulation (main.py)                          │
│  • Spawns N cars per generation                                       │
│  • Runs brain inference for each car each frame                       │
│  • Applies genetic algorithm when all cars crash                      │
│  • Manages traffic, obstacles, traffic lights                         │
│  • Generation timeout force-advances stalled generations              │
│  • Renders everything with Pygame (camera follows furthest car)       │
└────────────────────────────────────────────────────────────────────────┘

Window layout (three columns):

┌─────────────────┬──────────────────┬─────────────────┐
│   LEFT PANEL    │      CENTER      │   RIGHT PANEL   │
│   (420 px)      │   (road / cars)  │    (480 px)     │
│                 │                  │                 │
│  Radar Minimap  │   Road surface   │ Neural Network  │
│  (top 50%)      │   AI cars        │ (top ~68%)      │
│                 │   Traffic        │                 │
│  Training       │   Obstacles      │ Dashboard       │
│  Progress       │   Traffic lights │ (bottom ~32%)   │
│  (bottom 50%)   │                  │                 │
└─────────────────┴──────────────────┴─────────────────┘
```

### Module Responsibilities

| Module | Role |
|---|---|
| `main.py` | Entry point — simulation loop, GA logic, traffic/obstacle/light management, three-column rendering, generation timeout |
| `car.py` | Car physics, polygon collision, sensor wiring, brain save/load/mutate, stall detection |
| `sensor.py` | Ray-cast sensor: casts rays, detects intersections with borders and traffic |
| `road.py` | Straight-road geometry, borders, lane centers, and lane rendering |
| `torch_brain.py` | PyTorch `nn.Module` — configurable MLP mapping sensor inputs → 4 control outputs |
| `config.py` | `SimConfig` dataclass — typed parameters with JSON serialization and validation |
| `car_sprites.py` | Procedural car sprite generation (Lamborghini-style AI, sedan traffic, damaged overlay) |
| `visualizer.py` | Three-column HUD: left panel (radar minimap + training progress), right panel (live neural network graph + dashboard) |
| `gui.py` | Tkinter launcher — configure all parameters, writes `sim_config.json` |
| `tests/test_core.py` | Pytest suite covering geometry, fitness, GA, config, brain safety, obstacle detection, and edge cases |

---

## File Structure

```
SelfDrivingCar_Python/
├── main.py              # Visual simulation entry point
├── auto_train.py        # Headless trainer for fast curriculum learning
├── car.py               # Car class (physics, collision, brain interface)
├── sensor.py            # Ray-cast sensor system
├── road.py              # Road geometry and rendering
├── torch_brain.py       # PyTorch neural network (MLP)
├── config.py            # Configuration dataclass (SimConfig)
├── train_utils.py       # GA helpers (tournament selection, adaptive mutation)
├── car_sprites.py       # Procedural car sprite generation
├── visualizer.py        # Three-column HUD panels
├── gui.py               # Tkinter GUI launcher
├── requirements.txt     # Python dependencies
├── README.md            # This file
├── sim_config.json      # Generated by gui.py (runtime config)
├── best_brain.pth       # Saved neural-network weights
├── fitness_history.csv  # Training history exported on exit
└── tests/
    └── test_core.py     # Unit test suite (88 tests)
```

---

## Requirements

- **Python** 3.10+
- **Pygame** ≥ 2.1.0
- **PyTorch** ≥ 2.0.0
- **pytest** ≥ 7.0.0 (for running tests)

### Hardware

The simulation is CPU-only and lightweight. Optimised for low-end laptops:

- **Minimum:** Intel i3-1115G4 / 8 GB RAM / Intel UHD (runs smoothly at 45 FPS)
- **Recommended:** Any quad-core CPU with 8+ GB RAM
- No discrete GPU required (all PyTorch inference runs on CPU)

---

## Installation

```bash
# 1. Clone or download the project
cd SelfDrivingCar_Python

# 2. (Recommended) Create a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux / macOS

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Option A — Launch with GUI (recommended)

```bash
python gui.py        # Opens a Tkinter settings window
python main.py       # Starts the simulation with saved settings
```

### Option B — Launch directly (uses defaults or existing `sim_config.json`)

```bash
python main.py
```

### Option C — Headless training

```bash
python auto_train.py
python auto_train.py --gens 100 --pop 120
python auto_train.py --seed 42
python auto_train.py --seed 42 --fresh
```

`auto_train.py` uses a curriculum with traffic lights active in every phase. Later phases add obstacles and then NPC traffic on top of that base driving task. Passing `--seed` makes the trainer reproducible by seeding Python `random`, PyTorch, and the explicit RNG used for population spawning and curriculum world generation.

---

## Configuration

All parameters are stored in `sim_config.json` (created by `gui.py` or by hand).  
If the file is missing, sensible defaults are used.

| Parameter | Default | Description |
|---|---|---|
| `N` | 100 | Number of AI cars per generation |
| `MUTATION_RATE` | 0.15 | Standard deviation of Gaussian noise added to weights |
| `SELECTION_PERCENT` | 0.15 | Fraction of top cars selected as parents |
| `GENERATION_LIMIT` | 0 | Stop after this many generations (0 = unlimited) |
| `NETWORK_ARCH` | `"11,16,12,4"` | MLP layer sizes (input, hidden…, output) |
| `OBSTACLE_FREQ` | 0.01 | Probability of spawning an obstacle per frame |
| `SENSOR_COUNT` | 7 | Number of ray-cast sensor rays |
| `SENSOR_LENGTH` | 200 | Length of each sensor ray (pixels) |
| `CAR_MAX_SPEED` | 5.0 | Maximum forward speed of AI cars |
| `TRAFFIC_SPEED_MIN` | 2.0 | Minimum speed for NPC traffic cars |
| `TRAFFIC_SPEED_MAX` | 4.0 | Maximum speed for NPC traffic cars |
| `MAP_TYPE` | `"straight"` | Retained for backward compatibility; any value is normalised to `straight` |
| `SURVIVAL_WEIGHT` | 0.1 | Weight of frame lifetime in the fitness score |
| `OBSTACLE_BONUS` | 80.0 | Fitness bonus points per dodged obstacle |
| `MAX_TRAFFIC` | 6 | Maximum number of traffic cars active at once |
| `STALL_FRAMES_1` | 60 | Frames given to move `STALL_DIST_1` at start |
| `STALL_DIST_1` | 5.0 | Minimum distance required to survive Phase 1 stall |
| `STALL_FRAMES_2` | 200 | Frames given to move `STALL_DIST_2` in mid-run |
| `STALL_DIST_2` | 30.0 | Minimum distance required to survive Phase 2 stall |
| `LIGHT_SPACING` | 1200 | Pixel gap between successive traffic lights |
| `TRAFFIC_LIGHT_CYCLE` | 180 | Frames per red/green state before toggling |
| `MAX_OBSTACLES` | 10 | Maximum number of obstacles active at once |
| `GEN_TIMEOUT_FRAMES` | 900 | Frames before force-advancing to next generation |

> **Note:** `NETWORK_ARCH` first number should equal `SENSOR_COUNT` + 4 (sensors + lane position + speed + traffic-light proximity + red-light flag). The final number must be `4` (the four control outputs). The system auto-corrects input layer mismatches with an `[INFO]` log.

---

## Controls

| Key | Action |
|---|---|
| **R** | Reset — restart all cars from generation 1 |
| **S** | Save the best car's brain to `best_brain.pth` |
| **F** | Toggle **Fast Mode** — skips rendering for ~3× evolution speed |
| **Q** / close window | Quit |

The title bar displays real-time telemetry: generation number, best fitness, speed, FPS, and status.

---

## How It Works

### 1. Sensor Perception

Each AI car casts `SENSOR_COUNT` rays in a spread around its heading. Each ray returns an **offset** (0–1) indicating how close the nearest obstacle is (0 = touching, 1 = nothing detected). These offsets, along with four extra inputs (lane position, speed, traffic-light proximity, red-light flag), form the neural-network input vector.

### 2. Neural Network (Brain)

A fully connected MLP (`TorchBrain`) processes the sensor + state vector and outputs four sigmoid-activated values (0–1). Values above 0.5 are treated as "pressed":

| Output Index | Control |
|---|---|
| 0 | Forward |
| 1 | Left |
| 2 | Right |
| 3 | Reverse |

### 3. Physics

Each car has acceleration, friction, and angle-based steering. Position is updated every frame using trigonometric projection. Collision is detected via polygon intersection between the car's bounding quadrilateral and road borders / traffic polygons.

### 4. Genetic Algorithm

When every car in a generation has crashed (or been force-killed by timeout):

1. **Fitness Evaluation** — Cars are ranked by a composite score: `distance + (survival_frames × SURVIVAL_WEIGHT) + (obstacles_dodged × OBSTACLE_BONUS)`, modified by speed, lane discipline, marking/edge penalties, and traffic-light compliance.
2. **Elitism** — The absolute best performers are cloned directly to the next generation unharmed.
3. **Tournament Selection** — To choose parents for the rest of the pool, random groups of 4 cars are compared, and the fittest wins. This maintains genetic diversity better than simple top-k truncation.
4. **Mutation** — Each child is cloned from a single tournament-selected parent and receives Gaussian noise on its weights. There is no crossover — weight-level crossover on MLPs suffers from the *permutation symmetry* problem (hidden units in different parents have no alignment), so pure mutation is more principled.
5. **Adaptive Mutation** — The mutation rate decays over generations for exploitation, but automatically ramps back up when fitness stagnates (e.g., after 18+ stale generations) to encourage exploration.
6. **Diversity Injection** — A percentage of the new population consists of entirely random untrained brains to maintain a healthy gene pool.

### 5. Headless Curriculum

The headless trainer (`auto_train.py`) increases difficulty progressively:

1. **Phase 0** — Open road with active traffic lights. The agent learns forward driving, lane centering, and red-light compliance.
2. **Phase 1** — Sparse obstacles are added while traffic lights remain active.
3. **Phase 2** — Denser obstacles and slow NPC traffic are added, with traffic lights still active.
4. **Phase 3** — Dense randomized scenarios stress-test generalization.

### 6. Stall Detection & Generation Timeout

To prevent generations from stalling indefinitely:

- **Phase 1 — Non-starters:** Cars that haven't moved more than 5 px after 60 frames are killed.
- **Phase 2 — Slow-movers:** Cars that haven't moved more than 30 px after 200 frames are killed.
- **Generation timeout:** After ~900 frames (~20 s at 45 FPS), all remaining cars with less than 30 px of progress are force-killed, guaranteeing the generation ends and the training loop continues.

### 7. Brain Persistence

Press **S** to save the best brain. On restart (`R` or relaunch), the saved brain is loaded into car #0 and mutated copies populate the rest of the swarm — giving each generation a head start.

---

## Testing

```bash
python -m pytest tests/ -q
```

The test suite covers:

- **Geometry** — line-segment intersection (perpendicular, parallel, T-intersection, collinear, edge cases)
- **Car physics** — forward movement, steering, reverse, friction, polygon creation
- **Fitness** — composite score calculation, ranking, distance tracking
- **Genetic algorithm** — mutation noise, weight copying, tournament selection
- **Sensor** — ray generation, border/traffic/obstacle detection, single-ray edge case, no-hit handling
- **Obstacle** — collision detection (hit/miss), sensor ray intersection with obstacle rectangles
- **Config** — JSON round-trip, missing keys, invalid values, `top_k` calculation
- **Road** — straight-road border generation and lane centering
- **Brain safety** — save/load/mutate on DUMMY cars (no crash), architecture-mismatch recovery

---

## Known Limitations

- **No replay / visualization export** — there is no built-in mechanism to record or replay a run.
- **Single-threaded** — the simulation runs on one CPU core; brain inference is per-car and not GPU-accelerated.
- **Simplified traffic AI** — NPC cars drive straight and only slow down for traffic lights or cars directly ahead in the same lane.

---

## License

This project was developed as a final-year academic project. No external license is applied.
