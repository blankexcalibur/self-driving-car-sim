"""
Road module — straight-road geometry, borders, and lane layout.

The project now supports a single road type: a straight three-lane road with
fixed vertical borders. The `map_type` argument is retained only so older
config files do not crash, but any value is normalised to `"straight"`.
"""

import pygame


class Road:
    def __init__(self, x: float, width: float, lane_count: int = 3,
                 map_type: str = "straight") -> None:
        if map_type != "straight":
            print(f"[ROAD] Unsupported map_type '{map_type}', using 'straight'.")

        self.x = x
        self.width = width
        self.lane_count = lane_count
        self.map_type = "straight"
        self.left = x - width / 2
        self.right = x + width / 2
        self.borders = [
            [(self.left, -1000000), (self.left, 1000000)],
            [(self.right, -1000000), (self.right, 1000000)],
        ]
        self.border_buckets: None = None

    def get_nearby_segments(self, border_idx: int, y: float,
                            radius: float) -> list[tuple]:
        """Return the single straight border segment for compatibility."""
        _ = (y, radius)
        border = self.borders[border_idx]
        return [(border[0], border[1])]

    def get_lane_center(self, lane_index: int, y: float = 0) -> float:
        _ = y
        lane_width = self.width / self.lane_count
        return self.left + lane_width / 2 + lane_index * lane_width

    def get_marking_x(self, lane_index: int, y: float) -> float:
        """Return the x position of the lane marking to the right of a lane."""
        _ = y
        lane_width = self.width / self.lane_count
        return self.left + lane_index * lane_width

    def draw(self, screen: "pygame.Surface", offset: float) -> None:
        screen_h = screen.get_height()

        ASPHALT = (50, 50, 55)
        CURB = (180, 180, 170)
        LANE_DASH = (200, 200, 200)
        BORDER_CLR = (180, 180, 170)

        pygame.draw.rect(screen, CURB, (self.left - 4, 0, self.width + 8, screen_h))
        pygame.draw.rect(screen, ASPHALT, (self.left, 0, self.width, screen_h))

        lane_width = self.width / self.lane_count
        dash_height = 40
        gap_height = 40
        for i in range(self.lane_count + 1):
            x = self.left + i * lane_width
            if i == 0 or i == self.lane_count:
                pygame.draw.line(screen, BORDER_CLR, (x, 0), (x, screen_h), 4)
                continue

            period = dash_height + gap_height
            start_y = -((-offset) % period)
            y = start_y
            while y < screen_h:
                pygame.draw.line(
                    screen,
                    LANE_DASH,
                    (x, y),
                    (x, min(y + dash_height, screen_h)),
                    3,
                )
                y += period
