"""
Sensor module — implements ray-cast sensors for the car.

Each sensor casts a configurable number of rays in a spread around the car's
heading direction. Rays detect intersections with road borders and traffic car
polygons, returning the closest hit (offset 0–1, where 0 = at the car, 1 = at
ray tip). The AI uses these readings as inputs to its neural network.
"""

import pygame
import math

class Sensor:
    def __init__(self, car, ray_count=11, ray_length=250):
        self.car = car
        self.ray_count = ray_count
        self.ray_length = ray_length
        self.ray_spread = math.pi * 1.0 # 180 degrees — full forward hemisphere

        self.rays = []
        self.readings = []

        # Pre-allocated SRCALPHA surface for drawing the semi-transparent
        # "blind" portion of each ray (past the hit point).
        # Sized to the maximum possible ray diagonal; reused every frame.
        _diag = int(ray_length * 2) + 4
        self._blind_surf = pygame.Surface((_diag, _diag), pygame.SRCALPHA)
        # Pre-allocated glow surface — max glow_r is 8, so 32×32 covers all cases.
        # Reused every frame to avoid GC pressure from per-ray allocation.
        self._glow_surf = pygame.Surface((32, 32), pygame.SRCALPHA)

    def update(self, road_borders, traffic, obstacles=None):
        """Cast rays and detect intersections with road borders, traffic, and obstacles."""
        if obstacles is None:
            obstacles = []
        # Raycast logic — ALWAYS runs so AI cars can see the road, walls, and traffic
        self.rays = []
        for i in range(self.ray_count):
            # Calculate the angle of each ray
            if self.ray_count == 1:
                ray_angle = self.car.angle  # Single ray points straight ahead
            else:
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
            self.readings.append(self._get_reading(ray, road_borders, traffic, obstacles))

    def _get_reading(self, ray, road_borders, traffic, obstacles=None):
        """Return the closest intersection of the ray with any border, traffic car, or obstacle.

        Performance: straight roads expose a single border segment per side, so
        border testing stays constant-time.
        """
        if obstacles is None:
            obstacles = []
        touches = []
        car_y = self.car.y
        rl = self.ray_length + 50  # small padding

        # Use the road helper when a road reference exists.
        road = getattr(self.car, 'road', None)
        if road is not None and road.border_buckets is not None:
            # Kept for backward compatibility with the Road interface.
            for bi in range(len(road_borders)):
                for seg in road.get_nearby_segments(bi, car_y, rl):
                    touch = self.car._get_intersection(ray[0], ray[1], seg[0], seg[1])
                    if touch:
                        touches.append(touch)
        else:
            # Straight-road fallback.
            for border in road_borders:
                if len(border) == 2:
                    touch = self.car._get_intersection(ray[0], ray[1], border[0], border[1])
                    if touch:
                        touches.append(touch)
                else:
                    # Defensive fallback for multi-segment borders.
                    for j in range(len(border) - 1):
                        seg_y_min = min(border[j][1], border[j + 1][1])
                        seg_y_max = max(border[j][1], border[j + 1][1])
                        if seg_y_max < car_y - rl or seg_y_min > car_y + rl:
                            continue
                        touch = self.car._get_intersection(ray[0], ray[1], border[j], border[j + 1])
                        if touch:
                            touches.append(touch)
        
        # Check every traffic car's polygon lines
        for t in traffic:
            poly = t.polygon
            for j in range(len(poly)):
                touch = self.car._get_intersection(
                    ray[0], ray[1], 
                    poly[j], poly[(j + 1) % len(poly)]
                )
                if touch: touches.append(touch)

        # Check every obstacle (rectangles defined by x, y, width, height)
        for o in obstacles:
            ox, oy, ow, oh = o["x"], o["y"], o["width"], o["height"]
            # Convert obstacle rect to 4 corners (polygon)
            corners = [
                (ox - ow / 2, oy - oh / 2),
                (ox + ow / 2, oy - oh / 2),
                (ox + ow / 2, oy + oh / 2),
                (ox - ow / 2, oy + oh / 2),
            ]
            for j in range(4):
                touch = self.car._get_intersection(
                    ray[0], ray[1],
                    corners[j], corners[(j + 1) % 4]
                )
                if touch:
                    touches.append(touch)

        if not touches:
            return None
        else:
            # Return the closest touch (the one with the smallest offset)
            offsets = [t["offset"] for t in touches]
            return touches[offsets.index(min(offsets))]

    def draw(self, screen, offset):
        """Draw sensor rays with threat-level gradient coloring.

        Green → yellow → red based on proximity to detected objects.
        A pulsing glow circle appears at the hit point when very close.
        The 'blind' portion of each ray (past the hit) is drawn as a
        faint dashed-style line so you can still see the full reach.
        """
        if len(self.rays) != self.ray_count or len(self.readings) != self.ray_count:
            return

        for i in range(self.ray_count):
            start = self.rays[i][0]
            ray_end = self.rays[i][1]
            sx = start[0]
            sy = start[1] + offset
            rex = ray_end[0]
            rey = ray_end[1] + offset

            reading = self.readings[i]
            if reading:
                hit_x = reading["x"]
                hit_y = reading["y"] + offset
                proximity = 1.0 - reading["offset"]  # 1 = touching, 0 = far

                # Threat color: green (safe) → yellow (caution) → red (danger)
                if proximity < 0.35:
                    # Safe — green
                    r = int(40 + proximity * 200)
                    g = 220
                    b = int(60 - proximity * 60)
                elif proximity < 0.7:
                    # Caution — yellow/orange
                    frac = (proximity - 0.35) / 0.35
                    r = int(200 + frac * 55)
                    g = int(220 - frac * 100)
                    b = 20
                else:
                    # Danger — red, pulsing
                    frac = (proximity - 0.7) / 0.3
                    r = 255
                    g = int(120 - frac * 120)
                    b = int(20 - frac * 20)
                ray_color = (min(255, r), max(0, g), max(0, b))

                # Ray thickness increases with proximity (1–3 px)
                thickness = 1 if proximity < 0.4 else (2 if proximity < 0.75 else 3)

                # Draw the active ray (start → hit)
                pygame.draw.line(screen, ray_color, (sx, sy), (hit_x, hit_y), thickness)

                # Glow circle at the hit point — size pulses with proximity
                glow_r = max(2, int(proximity * 8))
                glow_alpha = int(80 + proximity * 175)
                glow_surf = self._glow_surf
                glow_surf.fill((0, 0, 0, 0))
                pygame.draw.circle(glow_surf, (*ray_color, glow_alpha),
                                   (glow_r * 2, glow_r * 2), glow_r)
                # Outer soft ring
                if proximity > 0.5:
                    pygame.draw.circle(glow_surf, (*ray_color, glow_alpha // 3),
                                       (glow_r * 2, glow_r * 2), glow_r + 2, 1)
                screen.blit(glow_surf, (int(hit_x) - glow_r * 2,
                                        int(hit_y) - glow_r * 2))

                # Draw the blind portion (hit → ray_end) as a faint transparent line.
                # We blit onto a pre-allocated SRCALPHA surface so the alpha channel
                # is honoured — drawing directly onto `screen` silently ignores alpha.
                bw, bh = self._blind_surf.get_size()
                self._blind_surf.fill((0, 0, 0, 0))          # clear to transparent
                # Translate coordinates so (hit_x, hit_y) lands at centre of surface
                cx, cy = bw // 2, bh // 2
                dx = rex - hit_x
                dy = rey - hit_y
                pygame.draw.line(
                    self._blind_surf, (40, 40, 50, 80),
                    (cx, cy),
                    (int(cx + dx), int(cy + dy)),
                    1,
                )
                screen.blit(self._blind_surf,
                            (int(hit_x) - cx, int(hit_y) - cy))
            else:
                # No reading — ray reaches full length, draw as safe green
                pygame.draw.line(screen, (40, 180, 60), (sx, sy), (rex, rey), 1)
