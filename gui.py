import tkinter as tk

root = tk.Tk()
root.title("Self-Driving Car Simulation Settings")

frame = tk.Frame(root, padx=20, pady=20)
frame.pack()

tk.Label(frame, text="Number of AI Cars:").pack()
car_count_var = tk.StringVar(value="100")
tk.Entry(frame, textvariable=car_count_var).pack()

tk.Label(frame, text="Mutation Rate:").pack()
mutation_var = tk.StringVar(value="0.1")
tk.Entry(frame, textvariable=mutation_var).pack()

tk.Label(frame, text="Selection Percentage (0.05-0.5):").pack()
selection_var = tk.StringVar(value="0.1")
tk.Entry(frame, textvariable=selection_var).pack()

tk.Label(frame, text="Generation Limit:").pack()
gen_limit_var = tk.StringVar(value="0")
tk.Entry(frame, textvariable=gen_limit_var).pack()

tk.Label(frame, text="AI Network Architecture (comma-separated, e.g. 5,8,4):").pack()
arch_var = tk.StringVar(value="5,8,4")
tk.Entry(frame, textvariable=arch_var).pack()

tk.Label(frame, text="Obstacle Frequency (0-1):").pack()
obstacle_var = tk.StringVar(value="0.0")
tk.Entry(frame, textvariable=obstacle_var).pack()

tk.Label(frame, text="Sensor Count:").pack()
sensor_count_var = tk.StringVar(value="5")
tk.Entry(frame, textvariable=sensor_count_var).pack()

tk.Label(frame, text="Sensor Length:").pack()
sensor_length_var = tk.StringVar(value="150")
tk.Entry(frame, textvariable=sensor_length_var).pack()

tk.Label(frame, text="Car Max Speed:").pack()
car_speed_var = tk.StringVar(value="5.0")
tk.Entry(frame, textvariable=car_speed_var).pack()

tk.Label(frame, text="Traffic Speed Range (min,max):").pack()
traffic_speed_var = tk.StringVar(value="2.0,4.0")
tk.Entry(frame, textvariable=traffic_speed_var).pack()

tk.Label(frame, text="Map/Track Type (straight,curved,random):").pack()
track_type_var = tk.StringVar(value="straight")
tk.Entry(frame, textvariable=track_type_var).pack()

tk.Label(frame, text="Camera/LiDAR Type (none, camera, lidar):").pack()
camera_type_var = tk.StringVar(value="none")
tk.Entry(frame, textvariable=camera_type_var).pack()

def start_sim():
    n = int(car_count_var.get())
    mutation = float(mutation_var.get())
    selection = float(selection_var.get())
    gen_limit = int(gen_limit_var.get())
    arch = arch_var.get()
    obstacle = float(obstacle_var.get())
    sensor_count = int(sensor_count_var.get())
    sensor_length = int(sensor_length_var.get())
    car_speed = float(car_speed_var.get())
    traffic_speed = traffic_speed_var.get().split(",")
    if len(traffic_speed) == 2:
        traffic_min = float(traffic_speed[0])
        traffic_max = float(traffic_speed[1])
    else:
        traffic_min = 2.0
        traffic_max = 4.0
    track_type = track_type_var.get()
    camera_type = camera_type_var.get()
    with open("sim_config.txt", "w") as f:
        f.write(f"{n}\n{mutation}\n{selection}\n{gen_limit}\n{arch}\n{obstacle}\n{sensor_count}\n{sensor_length}\n{car_speed}\n{traffic_min}\n{traffic_max}\n{track_type}\n{camera_type}\n")
    root.destroy()

tk.Button(frame, text="Start Simulation", command=start_sim).pack(pady=10)

root.mainloop()
