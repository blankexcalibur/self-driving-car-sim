import pygame
import sys
import os
from car import Car
from road import Road
import random
import copy
import torch # Importing torch for tensor operations in brain crossover

# Initialize Pygame
pygame.init()

# Constants
WIDTH, HEIGHT = 400, 800
SCREEN = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Self-Driving Car Simulation")
CLOCK = pygame.time.Clock()

# --- EVOLUTION SETTINGS ---
# Read config from GUI if available
# Parameter order in sim_config.txt:
# N, MUTATION_RATE, SELECTION_PERCENT, GENERATION_LIMIT, NETWORK_ARCH, OBSTACLE_FREQ, SENSOR_COUNT, SENSOR_LENGTH, CAR_MAX_SPEED, TRAFFIC_SPEED_MIN, TRAFFIC_SPEED_MAX, MAP_TYPE

def parse_config():
    defaults = {
        'N': 100,
        'MUTATION_RATE': 0.1,
        'SELECTION_PERCENT': 0.1,
        'GENERATION_LIMIT': 0,
        'NETWORK_ARCH': '5,8,4',
        'OBSTACLE_FREQ': 0.05,  # Set a small default so obstacles appear
        'SENSOR_COUNT': 5,
        'SENSOR_LENGTH': 150,
        'CAR_MAX_SPEED': 5.0,
        'TRAFFIC_SPEED_MIN': 2.0,
        'TRAFFIC_SPEED_MAX': 4.0,
        'MAP_TYPE': 'straight',
        'CAMERA_TYPE': 'none',
    }
    if os.path.exists("sim_config.txt"):
        with open("sim_config.txt") as f:
            lines = [l.strip() for l in f.readlines()]
        try:
            N = int(lines[0])
            MUTATION_RATE = float(lines[1])
            SELECTION_PERCENT = float(lines[2]) if len(lines) > 2 else defaults['SELECTION_PERCENT']
            GENERATION_LIMIT = int(lines[3]) if len(lines) > 3 else defaults['GENERATION_LIMIT']
            NETWORK_ARCH = lines[4] if len(lines) > 4 else defaults['NETWORK_ARCH']
            OBSTACLE_FREQ = float(lines[5]) if len(lines) > 5 else defaults['OBSTACLE_FREQ']
            SENSOR_COUNT = int(lines[6]) if len(lines) > 6 else defaults['SENSOR_COUNT']
            SENSOR_LENGTH = int(lines[7]) if len(lines) > 7 else defaults['SENSOR_LENGTH']
            CAR_MAX_SPEED = float(lines[8]) if len(lines) > 8 else defaults['CAR_MAX_SPEED']
            TRAFFIC_SPEED_MIN = float(lines[9]) if len(lines) > 9 else defaults['TRAFFIC_SPEED_MIN']
            TRAFFIC_SPEED_MAX = float(lines[10]) if len(lines) > 10 else defaults['TRAFFIC_SPEED_MAX']
            MAP_TYPE = lines[11] if len(lines) > 11 else defaults['MAP_TYPE']
            CAMERA_TYPE = lines[12] if len(lines) > 12 else defaults['CAMERA_TYPE']
        except Exception as e:
            print("Error parsing sim_config.txt, using defaults:", e)
            N = defaults['N']
            MUTATION_RATE = defaults['MUTATION_RATE']
            SELECTION_PERCENT = defaults['SELECTION_PERCENT']
            GENERATION_LIMIT = defaults['GENERATION_LIMIT']
            NETWORK_ARCH = defaults['NETWORK_ARCH']
            OBSTACLE_FREQ = defaults['OBSTACLE_FREQ']
            SENSOR_COUNT = defaults['SENSOR_COUNT']
            SENSOR_LENGTH = defaults['SENSOR_LENGTH']
            CAR_MAX_SPEED = defaults['CAR_MAX_SPEED']
            TRAFFIC_SPEED_MIN = defaults['TRAFFIC_SPEED_MIN']
            TRAFFIC_SPEED_MAX = defaults['TRAFFIC_SPEED_MAX']
            MAP_TYPE = defaults['MAP_TYPE']
            CAMERA_TYPE = defaults['CAMERA_TYPE']
    else:
        N = defaults['N']
        MUTATION_RATE = defaults['MUTATION_RATE']
        SELECTION_PERCENT = defaults['SELECTION_PERCENT']
        GENERATION_LIMIT = defaults['GENERATION_LIMIT']
        NETWORK_ARCH = defaults['NETWORK_ARCH']
        OBSTACLE_FREQ = defaults['OBSTACLE_FREQ']
        SENSOR_COUNT = defaults['SENSOR_COUNT']
        SENSOR_LENGTH = defaults['SENSOR_LENGTH']
        CAR_MAX_SPEED = defaults['CAR_MAX_SPEED']
        TRAFFIC_SPEED_MIN = defaults['TRAFFIC_SPEED_MIN']
        TRAFFIC_SPEED_MAX = defaults['TRAFFIC_SPEED_MAX']
        MAP_TYPE = defaults['MAP_TYPE']
        CAMERA_TYPE = defaults['CAMERA_TYPE']
    return (N, MUTATION_RATE, SELECTION_PERCENT, GENERATION_LIMIT, NETWORK_ARCH, OBSTACLE_FREQ, SENSOR_COUNT, SENSOR_LENGTH, CAR_MAX_SPEED, TRAFFIC_SPEED_MIN, TRAFFIC_SPEED_MAX, MAP_TYPE, CAMERA_TYPE)

# Read all parameters
(N, MUTATION_RATE, SELECTION_PERCENT, GENERATION_LIMIT, NETWORK_ARCH, OBSTACLE_FREQ, SENSOR_COUNT, SENSOR_LENGTH, CAR_MAX_SPEED, TRAFFIC_SPEED_MIN, TRAFFIC_SPEED_MAX, MAP_TYPE, CAMERA_TYPE) = parse_config()

cars = []
road = Road(WIDTH // 2, WIDTH * 0.9, map_type=MAP_TYPE)

# Spawn N cars with parameterized sensors and max speed
for i in range(N):
    start_y = HEIGHT * 0.7
    # Always spawn in the center of lane 1 (not on a border)
    lane_center = road.get_lane_center(1, start_y)
    cars.append(Car(
        lane_center, start_y, 30, 50, "AI",
        sensor_count=SENSOR_COUNT, sensor_length=SENSOR_LENGTH, max_speed=CAR_MAX_SPEED, network_arch=NETWORK_ARCH, camera_type="none"  # Force rays for now
    ))

GENERATION = 1
TOP_K = max(2, int(N * SELECTION_PERCENT))  # Top X% survive as parents
GENERATION_LIMIT = int(GENERATION_LIMIT)

# Helper: Copy brain weights from one car to another

def copy_brain_weights(src_car, dst_car):
    dst_car.brain.load_state_dict(copy.deepcopy(src_car.brain.state_dict()))

def crossover_brains(parent1, parent2, child):
    """Uniform crossover: randomly choose each weight/bias from one of the parents."""
    state1 = parent1.brain.state_dict()
    state2 = parent2.brain.state_dict()
    new_state = {}
    for k in state1:
        # For each parameter, randomly choose from parent1 or parent2
        mask = torch.randint(0, 2, state1[k].shape, dtype=torch.bool)
        new_param = state1[k].clone()
        new_param[mask] = state2[k][mask]
        new_state[k] = new_param
    child.brain.load_state_dict(new_state)

# --- PyTorch brain save/load/mutate ---
BRAIN_PATH = "best_brain.pth"

def next_generation():
    global cars, GENERATION
    # Select top K cars (lowest y = furthest ahead)
    sorted_cars = sorted(cars, key=lambda c: c.y)
    parents = sorted_cars[:TOP_K]
    # Always keep the best car
    new_cars = [Car(road.get_lane_center(1), HEIGHT * 0.7, 30, 50, "AI",
                    sensor_count=SENSOR_COUNT, sensor_length=SENSOR_LENGTH, max_speed=CAR_MAX_SPEED, network_arch=NETWORK_ARCH, camera_type=CAMERA_TYPE)
                for _ in range(N)]
    # Copy parent brains to new population
    for i in range(N):
        if i < TOP_K:
            copy_brain_weights(parents[i], new_cars[i])
        else:
            p1, p2 = random.sample(parents, 2)
            crossover_brains(p1, p2, new_cars[i])
            new_cars[i].mutate_brain(mutation_rate=MUTATION_RATE)
    cars = new_cars
    GENERATION += 1
    print(f"Generation {GENERATION} started!")

# Load the best brain if it exists, and mutate for all but the best
if os.path.exists(BRAIN_PATH):
    cars[0].load_brain(BRAIN_PATH)
    for i in range(1, len(cars)):
        cars[i].load_brain(BRAIN_PATH)
        cars[i].mutate_brain(mutation_rate=MUTATION_RATE)

# --- Setup Traffic ---
# We create cars that just drive straight in specific lanes
traffic = []
def spawn_traffic(reference_y):
    # If there are fewer than 15 traffic cars, spawn more far ahead
    if len(traffic) < 15:
        lane = random.randint(0, road.lane_count - 1)
        y_pos = reference_y - random.randint(300, 1000)
        lane_center = road.get_lane_center(lane, y_pos)
        # Prevent overlapping traffic cars
        for t in traffic:
            if abs(t.y - y_pos) < 60 and abs(t.x - lane_center) < 40:
                return  # Skip spawn if too close to another traffic car
        new_npc = Car(lane_center, y_pos, 30, 50, "DUMMY", max_speed=random.uniform(TRAFFIC_SPEED_MIN, TRAFFIC_SPEED_MAX))
        traffic.append(new_npc)
    # Remove traffic cars that are far behind to save memory
    for t in traffic[:]:
        if t.y > reference_y + 800:
            traffic.remove(t)
    # Traffic car collision avoidance
    for t in traffic:
        # Find cars ahead in the same lane
        same_lane_cars = [other for other in traffic if other is not t and abs(other.x - t.x) < 1]
        cars_ahead = [other for other in same_lane_cars if 0 < t.y - other.y < 60]
        if cars_ahead:
            t.speed = min(t.speed, 0.5)  # Slow/stop if car ahead is too close
        else:
            t.speed = min(t.speed + t.acceleration, t.max_speed)

# --- Setup Obstacles ---
obstacles = []
def spawn_obstacle(reference_y):
    import random
    if OBSTACLE_FREQ > 0 and random.random() < OBSTACLE_FREQ:
        lane = random.randint(0, road.lane_count - 1)
        y_pos = reference_y - random.randint(600, 2000)
        lane_center = road.get_lane_center(lane, y_pos)
        obstacles.append({
            'lane': lane,
            'y': y_pos,
            'x': lane_center,
            'width': 30,
            'height': 30
        })
    # Remove obstacles that are far behind
    for o in obstacles[:]:
        if o['y'] > reference_y + 800:
            obstacles.remove(o)

# --- Advanced Traffic Rules ---
# Add traffic lights and right-of-way logic
traffic_lights = [
    {"y": -500, "state": "green", "timer": 0},
    {"y": 0, "state": "red", "timer": 0},
    {"y": 500, "state": "green", "timer": 0}
]
TRAFFIC_LIGHT_CYCLE = 180  # frames per cycle

# Main Game Loop
while True:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            sys.exit()

        # Press 'R' to reset the car if it gets stuck or damaged
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_r:
                cars = [Car(road.get_lane_center(1), HEIGHT * 0.7, 30, 50, "AI",
                            sensor_count=SENSOR_COUNT, sensor_length=SENSOR_LENGTH, max_speed=CAR_MAX_SPEED, network_arch=NETWORK_ARCH, camera_type=CAMERA_TYPE)
                        for _ in range(N)]
                if os.path.exists(BRAIN_PATH):
                    cars[0].load_brain(BRAIN_PATH)
                    for i in range(1, len(cars)):
                        cars[i].load_brain(BRAIN_PATH)
                        cars[i].mutate_brain(mutation_rate=MUTATION_RATE)
                traffic.clear()
                GENERATION = 1

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_s: # Press S to Save the current best car
                best_car = min(cars, key=lambda c: c.y)
                best_car.save_brain(BRAIN_PATH)
                print("Brain Saved!")

    # Find the car that is furthest up (lowest Y value)
    best_car = min(cars, key=lambda c: c.y)

    # Update Traffic
    spawn_traffic(best_car.y)
    for t in traffic:
        # Lane-following logic: keep traffic cars centered in their lane
        lane_idx = min(road.lane_count - 1, max(0, int((t.x - road.left) // (road.width / road.lane_count))))
        t.x = road.get_lane_center(lane_idx, t.y)
        t.update(road.borders, [])

    # Update Obstacles
    spawn_obstacle(best_car.y)
    # Draw obstacles
    for o in obstacles:
        pygame.draw.rect(SCREEN, (120, 60, 60), (o['x'] - o['width']//2, o['y'] + render_offset, o['width'], o['height']))

    # Update logic
    all_crashed = True
    render_offset = -best_car.y + HEIGHT * 0.7
    for car in cars:
        car.update(road.borders, traffic, screen=SCREEN, render_offset=render_offset)
        for o in obstacles:
            if (abs(car.x - o['x']) < (o['width'] + car.width) // 2 and
                abs(car.y - o['y']) < (o['height'] + car.height) // 2):
                car.damaged = True
        if not car.damaged:
            all_crashed = False

    # --- Update traffic lights ---
    for light in traffic_lights:
        light["timer"] += 1
        if light["timer"] > TRAFFIC_LIGHT_CYCLE:
            light["timer"] = 0
            light["state"] = "green" if light["state"] == "red" else "red"

    # --- Draw traffic lights ---
    for light in traffic_lights:
        color = (0,255,0) if light["state"] == "green" else (255,0,0)
        pygame.draw.circle(SCREEN, color, (int(road.get_lane_center(1, light["y"])), int(light["y"] + render_offset)), 15)

    # Traffic car obeys traffic lights
    for t in traffic:
        for light in traffic_lights:
            if abs(t.y - light["y"]) < 30:
                if light["state"] == "red":
                    t.speed = min(t.speed, 0.5)  # slow/stop at red
                else:
                    t.speed = min(t.speed + t.acceleration, t.max_speed)

    # AI cars: right-of-way logic (stop if traffic car is stopped at red light ahead)
    for car in cars:
        for t in traffic:
            # Only slow if traffic car is close ahead in the same lane
            same_lane = abs(car.x - t.x) < (road.width / road.lane_count) / 2
            close_ahead = (t.y < car.y) and (abs(car.y - t.y) < 100)
            for light in traffic_lights:
                if light["state"] == "red" and abs(t.y - light["y"]) < 30 and same_lane and close_ahead:
                    car.speed = min(car.speed, 0.5)

    # If all cars are crashed, start next generation
    if all_crashed:
        next_generation()
        traffic.clear()
        continue

    # Update Window Title with Telemetry
    status = "CRASHED" if best_car.damaged else "Driving"
    pygame.display.set_caption(f"Gen {GENERATION} | AI Car | Speed: {round(best_car.speed, 2)} | Status: {status} | Press 'R' to Reset")

    # Drawing
    SCREEN.fill((100, 100, 100)) # Road Grey
    render_offset = -best_car.y + HEIGHT * 0.7
    road.draw(SCREEN, render_offset)
    for t in traffic:
        t.draw(SCREEN, render_offset)
    for car in cars:
        car.draw(SCREEN, render_offset, is_best=(car is best_car))
    pygame.display.flip()
    CLOCK.tick(60)

# --- Map/Track Type Support ---
# Road class now accepts map_type, but only 'straight' is implemented.
# To implement 'curved' or 'random', you would:
# - Add logic in Road to generate borders and lane centers based on curves or random paths.
# - Update car movement and sensor logic to follow the new road geometry.
# For now, only straight roads are supported, but the code is ready for extension.