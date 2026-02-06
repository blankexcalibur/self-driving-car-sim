import pygame
import math
import numpy as np

class Sensor:
    def __init__(self, car, ray_count=11, ray_length=250, camera_type="none"):
        self.car = car
        self.camera_type = camera_type
        self.ray_count = ray_count
        self.ray_length = ray_length
        self.ray_spread = math.pi * 0.8 # 80 degrees

        self.rays = []
        self.readings = []
        self.camera_image = None  # For camera mode

    def update(self, road_borders, traffic, screen=None, render_offset=0):
        if self.camera_type == "none":
            self.rays = []
            self.readings = []
            self.camera_image = None
            return
        if self.camera_type == "camera" and screen is not None:
            # Capture a small region in front of the car as a 'camera image'
            cam_w, cam_h = 40, 40
            dx = -math.sin(self.car.angle) * 40
            dy = -math.cos(self.car.angle) * 40
            cx = int(self.car.x + dx)
            cy = int(self.car.y + dy + render_offset)
            rect = pygame.Rect(cx - cam_w//2, cy - cam_h//2, cam_w, cam_h)
            sub = screen.subsurface(rect).copy()
            arr = pygame.surfarray.pixels3d(sub)
            gray = np.dot(arr[...,:3], [0.299, 0.587, 0.114])
            gray = gray / 255.0
            self.camera_image = gray.astype(np.float32)
        else:
            self.camera_image = None
        # For 'lidar' and 'camera', use rays for now (future: add camera logic)
        self.rays = []
        for i in range(self.ray_count):
            # Calculate the angle of each ray
            ray_angle = self.car.angle + (
                (self.ray_spread / 2) - (i * self.ray_spread / (self.ray_count - 1))
            )
            
            start = (self.car.x, self.car.y)
            end = (
                self.car.x - math.sin(ray_angle) * self.ray_length,
                self.car.y - math.cos(ray_angle) * self.ray_length
            )
            self.rays.append([start, end])
        
        # We will add collision logic for these rays next!
        self.readings = []
        for ray in self.rays:
            # Call the existing _get_reading method (was mistakenly _cast_ray)
            self.readings.append(self._get_reading(ray, road_borders, traffic))

    def _get_reading(self, ray, road_borders, traffic):
        touches = []
        for border in road_borders:
            touch = self.car._get_intersection(ray[0], ray[1], border[0], border[1])
            if touch:
                touches.append(touch)
        
        # NEW: Check every traffic car's polygon lines
        for t in traffic:
            poly = t.polygon
            for j in range(len(poly)):
                touch = self.car._get_intersection(
                    ray[0], ray[1], 
                    poly[j], poly[(j + 1) % len(poly)]
                )
                if touch: touches.append(touch)

        if not touches:
            return None
        else:
            # Return the closest touch (the one with the smallest offset)
            offsets = [t["offset"] for t in touches]
            return touches[offsets.index(min(offsets))]

    def draw(self, screen, offset):
        # Only draw if rays and readings are the expected length
        if len(self.rays) != self.ray_count or len(self.readings) != self.ray_count:
            return  # Skip drawing if not enough rays/readings
        for i in range(self.ray_count):
            end = self.rays[i][1]
            if self.readings[i]:
                end = (self.readings[i]["x"], self.readings[i]["y"])

            # Draw the actual sensor ray (Yellow)
            pygame.draw.line(screen, (255, 255, 0), 
                             (self.rays[i][0][0], self.rays[i][0][1] + offset), 
                             (end[0], end[1] + offset), 2)
            
            # Draw the "blind" part of the ray (Black/Grey)
            pygame.draw.line(screen, (50, 50, 50), 
                             (end[0], end[1] + offset), 
                             (self.rays[i][1][0], self.rays[i][1][1] + offset), 2)