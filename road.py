import pygame
import math

class Road:
    def __init__(self, x, width, lane_count=3, map_type="straight"):
        self.x = x
        self.width = width
        self.lane_count = lane_count
        self.map_type = map_type
        self.left = x - width / 2
        self.right = x + width / 2
        # Borders for collision
        if map_type == "curved":
            # Example: simple sine wave curve for demonstration
            self.curve_amplitude = 100
            self.curve_frequency = 0.002
            self.borders = self._generate_curved_borders()
        elif map_type == "random":
            # Example: random lane center offsets
            self.random_offsets = [math.sin(i * 0.5) * 80 for i in range(100)]
            self.borders = self._generate_random_borders()
        else:
            self.borders = [
                [(self.left, -1000000), (self.left, 1000000)],
                [(self.right, -1000000), (self.right, 1000000)]
            ]

    def _generate_curved_borders(self):
        # Generate left/right borders as sine waves
        borders = []
        for side in [self.left, self.right]:
            border = []
            for y in range(-1000, 1000, 20):
                x = side + math.sin(y * self.curve_frequency) * self.curve_amplitude
                border.append((x, y))
            borders.append(border)
        return borders

    def _generate_random_borders(self):
        # Generate borders with random offsets
        borders = []
        for side in [self.left, self.right]:
            border = []
            for i, y in enumerate(range(-1000, 1000, 20)):
                offset = self.random_offsets[i % len(self.random_offsets)]
                x = side + offset
                border.append((x, y))
            borders.append(border)
        return borders

    def get_lane_center(self, lane_index, y=0):
        lane_width = self.width / self.lane_count
        center_x = self.left + lane_width / 2 + lane_index * lane_width
        if self.map_type == "curved":
            center_x += math.sin(y * self.curve_frequency) * self.curve_amplitude
        elif self.map_type == "random":
            idx = int((y + 1000) // 20) % len(self.random_offsets)
            center_x += self.random_offsets[idx]
        return center_x

    def draw(self, screen, offset):
        # Draw road surface
        pygame.draw.rect(screen, (100, 100, 100), (self.left, 0, self.width, 800))
        # Draw lane markings at every lane boundary (not just center/right)
        dash_height = 40
        gap_height = 40
        lane_width = self.width / self.lane_count
        for i in range(self.lane_count + 1):
            x = self.left + i * lane_width
            # Don't draw solid borders (left/right) as dashed
            if i == 0 or i == self.lane_count:
                pygame.draw.line(screen, (255, 255, 255), (x, 0), (x, 800), 10)
            else:
                for y in range(-1000, 1000, dash_height + gap_height):
                    pygame.draw.line(screen, (255, 255, 255),
                                     (x, y + (offset % (dash_height + gap_height))),
                                     (x, y + dash_height + (offset % (dash_height + gap_height))), 5)
        # Draw borders (for curved/random)
        for border in self.borders:
            for i in range(len(border) - 1):
                pygame.draw.line(screen, (255, 255, 255),
                                 (border[i][0], border[i][1] + offset),
                                 (border[i+1][0], border[i+1][1] + offset), 10)