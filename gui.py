"""
GUI configuration launcher — Tkinter interface for setting simulation parameters.

Run this script before main.py to configure:
  - Number of AI cars, mutation rate, selection percentage, generation limit
  - Network architecture, sensor count/length, car speed, traffic speed range
  - Straight-road simulation settings

Settings are saved to sim_config.json and loaded by main.py at startup.
"""

import tkinter as tk
from tkinter import messagebox
import json

from config import SimConfig


def launch_gui() -> None:
    root = tk.Tk()
    root.title("Self-Driving Car Simulation Settings")

    frame = tk.Frame(root, padx=20, pady=20)
    frame.pack()

    tk.Label(frame, text="Number of AI Cars:").pack()
    car_count_var = tk.StringVar(value="100")
    tk.Entry(frame, textvariable=car_count_var).pack()

    tk.Label(frame, text="Mutation Rate:").pack()
    mutation_var = tk.StringVar(value="0.15")
    tk.Entry(frame, textvariable=mutation_var).pack()

    tk.Label(frame, text="Selection Percentage (0.05-0.5):").pack()
    selection_var = tk.StringVar(value="0.15")
    tk.Entry(frame, textvariable=selection_var).pack()

    tk.Label(frame, text="Generation Limit:").pack()
    gen_limit_var = tk.StringVar(value="0")
    tk.Entry(frame, textvariable=gen_limit_var).pack()

    tk.Label(frame, text="AI Network Architecture (comma-separated, e.g. 11,16,12,4):").pack()
    arch_var = tk.StringVar(value="11,16,12,4")
    tk.Entry(frame, textvariable=arch_var).pack()

    tk.Label(frame, text="Obstacle Frequency (0-1):").pack()
    obstacle_var = tk.StringVar(value="0.01")
    tk.Entry(frame, textvariable=obstacle_var).pack()

    tk.Label(frame, text="Sensor Count:").pack()
    sensor_count_var = tk.StringVar(value="7")
    tk.Entry(frame, textvariable=sensor_count_var).pack()

    tk.Label(frame, text="Sensor Length:").pack()
    sensor_length_var = tk.StringVar(value="200")
    tk.Entry(frame, textvariable=sensor_length_var).pack()

    tk.Label(frame, text="Car Max Speed:").pack()
    car_speed_var = tk.StringVar(value="5.0")
    tk.Entry(frame, textvariable=car_speed_var).pack()

    tk.Label(frame, text="Traffic Speed Range (min,max):").pack()
    traffic_speed_var = tk.StringVar(value="2.0,4.0")
    tk.Entry(frame, textvariable=traffic_speed_var).pack()

    tk.Label(frame, text="Survival Weight (frames_alive multiplier, default 0.1):").pack()
    survival_weight_var = tk.StringVar(value="0.1")
    tk.Entry(frame, textvariable=survival_weight_var).pack()

    tk.Label(frame, text="Obstacle Bonus (score per obstacle dodged, default 80.0):").pack()
    obstacle_bonus_var = tk.StringVar(value="80.0")
    tk.Entry(frame, textvariable=obstacle_bonus_var).pack()

    tk.Label(frame, text="Max Traffic Cars (default 6):").pack()
    max_traffic_var = tk.StringVar(value="6")
    tk.Entry(frame, textvariable=max_traffic_var).pack()

    tk.Label(frame, text="Stall Phase 1 — frames before kill (default 60):").pack()
    stall_f1_var = tk.StringVar(value="60")
    tk.Entry(frame, textvariable=stall_f1_var).pack()

    tk.Label(frame, text="Stall Phase 1 — min distance px (default 5):").pack()
    stall_d1_var = tk.StringVar(value="5.0")
    tk.Entry(frame, textvariable=stall_d1_var).pack()

    tk.Label(frame, text="Stall Phase 2 — frames before kill (default 200):").pack()
    stall_f2_var = tk.StringVar(value="200")
    tk.Entry(frame, textvariable=stall_f2_var).pack()

    tk.Label(frame, text="Stall Phase 2 — min distance px (default 30):").pack()
    stall_d2_var = tk.StringVar(value="30.0")
    tk.Entry(frame, textvariable=stall_d2_var).pack()

    tk.Label(frame, text="Traffic Light Spacing px (default 1200):").pack()
    light_spacing_var = tk.StringVar(value="1200")
    tk.Entry(frame, textvariable=light_spacing_var).pack()

    tk.Label(frame, text="Traffic Light Cycle frames (default 180):").pack()
    light_cycle_var = tk.StringVar(value="180")
    tk.Entry(frame, textvariable=light_cycle_var).pack()

    tk.Label(frame, text="Max Obstacles (default 10):").pack()
    max_obstacles_var = tk.StringVar(value="10")
    tk.Entry(frame, textvariable=max_obstacles_var).pack()

    tk.Label(frame, text="Gen Timeout Frames (default 900):").pack()
    gen_timeout_var = tk.StringVar(value="900")
    tk.Entry(frame, textvariable=gen_timeout_var).pack()

    tk.Label(frame, text="Map/Track Type: Straight only").pack()

    def start_sim() -> None:
        try:
            n = int(car_count_var.get())
            mutation = float(mutation_var.get())
            selection = float(selection_var.get())
            gen_limit = int(gen_limit_var.get())
            arch = arch_var.get().strip()
            obstacle = float(obstacle_var.get())
            sensor_count = int(sensor_count_var.get())
            sensor_length = int(sensor_length_var.get())
            car_speed = float(car_speed_var.get())
            survival_weight = float(survival_weight_var.get())
            obstacle_bonus = float(obstacle_bonus_var.get())
            max_traffic = int(max_traffic_var.get())
            stall_f1 = int(stall_f1_var.get())
            stall_d1 = float(stall_d1_var.get())
            stall_f2 = int(stall_f2_var.get())
            stall_d2 = float(stall_d2_var.get())
            light_spacing = int(light_spacing_var.get())
            light_cycle = int(light_cycle_var.get())
            max_obstacles = int(max_obstacles_var.get())
            gen_timeout = int(gen_timeout_var.get())
        except ValueError as e:
            messagebox.showerror("Invalid Input", f"Please check your inputs:\n{e}")
            return
        traffic_speed = traffic_speed_var.get().split(",")
        if len(traffic_speed) == 2:
            try:
                traffic_min = float(traffic_speed[0])
                traffic_max = float(traffic_speed[1])
            except ValueError:
                traffic_min, traffic_max = 2.0, 4.0
        else:
            traffic_min = 2.0
            traffic_max = 4.0
        config = SimConfig(
            N=n,
            MUTATION_RATE=mutation,
            SELECTION_PERCENT=selection,
            GENERATION_LIMIT=gen_limit,
            NETWORK_ARCH=arch,
            OBSTACLE_FREQ=obstacle,
            SENSOR_COUNT=sensor_count,
            SENSOR_LENGTH=sensor_length,
            CAR_MAX_SPEED=car_speed,
            TRAFFIC_SPEED_MIN=traffic_min,
            TRAFFIC_SPEED_MAX=traffic_max,
            MAP_TYPE="straight",
            SURVIVAL_WEIGHT=survival_weight,
            OBSTACLE_BONUS=obstacle_bonus,
            MAX_TRAFFIC=max_traffic,
            STALL_FRAMES_1=stall_f1,
            STALL_DIST_1=stall_d1,
            STALL_FRAMES_2=stall_f2,
            STALL_DIST_2=stall_d2,
            LIGHT_SPACING=light_spacing,
            TRAFFIC_LIGHT_CYCLE=light_cycle,
            MAX_OBSTACLES=max_obstacles,
            GEN_TIMEOUT_FRAMES=gen_timeout,
        )
        with open("sim_config.json", "w") as f:
            json.dump(config.to_dict(), f, indent=4)
        root.destroy()

    tk.Button(frame, text="Start Simulation", command=start_sim).pack(pady=10)

    root.mainloop()


if __name__ == "__main__":
    launch_gui()
