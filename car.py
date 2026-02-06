from torch_brain import TorchBrain
import torch
import pygame
import math

class Car:
    def __init__(self, x, y, width, height, control_type="AI", max_speed=6, sensor_count=7, sensor_length=250, network_arch=None, camera_type="none"):
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.control_type = control_type
        self.camera_type = camera_type
        self.use_cnn = (camera_type == "camera")
        self.sensor_count = sensor_count
        self.sensor_length = sensor_length
        if control_type == "AI":
            if self.use_cnn:
                self.brain = TorchBrain(sensor_count=None, output_size=4, use_cnn=True)  # CNN ignores sensor_count
            else:
                if network_arch is not None:
                    try:
                        arch_list = [int(x) for x in network_arch.split(",")]
                        if arch_list[0] != sensor_count:
                            print(f"[ERROR] Network architecture input size ({arch_list[0]}) does not match sensor count ({sensor_count}). Overriding to {sensor_count}.")
                            self.brain = TorchBrain(sensor_count=sensor_count, output_size=4)
                        else:
                            self.brain = TorchBrain(sensor_count=sensor_count, network_arch=network_arch, output_size=4)
                    except Exception as e:
                        print(f"[ERROR] Invalid network_arch '{network_arch}': {e}. Using default architecture.")
                        self.brain = TorchBrain(sensor_count=sensor_count, output_size=4)
                else:
                    self.brain = TorchBrain(sensor_count=sensor_count, output_size=4)
        
        self.speed = 0
        self.acceleration = 0.2
        self.max_speed = 6
        self.friction = 0.05
        self.angle = 0
        self.damaged = False

        from sensor import Sensor # Import here to avoid circular imports
        self.sensor = Sensor(self, ray_count=sensor_count, ray_length=sensor_length, camera_type=camera_type)
        self.polygon = self._create_polygon() # This will hold our 4 corners

        # Initialize AI controls for all cars
        self.ai_controls = {
            "forward": False,
            "left": False,
            "right": False,
            "reverse": False
        }

    def update(self, road_borders, traffic, screen=None, render_offset=0):
        if not self.damaged:
            self._move()
            if self.control_type == "AI":
                self.polygon = self._create_polygon()
                self.damaged = self._assess_damage(road_borders,traffic)
            else:
                self.polygon = self._create_polygon()
                self.damaged = False
        self.sensor.update(road_borders, traffic, screen=screen, render_offset=render_offset)
        if self.control_type == "AI" and not self.damaged:
            if self.camera_type == "camera" and self.sensor.camera_image is not None:
                # Flatten camera image and use as input
                cam_flat = torch.tensor(self.sensor.camera_image.flatten(), dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    outputs = self.brain(cam_flat).squeeze().numpy()
            else:
                offsets = []
                for r in self.sensor.readings:
                    if r is None:
                        offsets.append(0)
                    else:
                        offsets.append(1 - r["offset"])
                # Ensure correct input size
                if len(offsets) == 0:
                    offsets = [0.0] * self.sensor_count  # Use actual sensor count
                inputs = torch.tensor(offsets, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    outputs = self.brain(inputs).squeeze().numpy()
            self.ai_controls["forward"] = outputs[0] > 0.5
            self.ai_controls["left"] = outputs[1] > 0.5
            self.ai_controls["right"] = outputs[2] > 0.5
            self.ai_controls["reverse"] = outputs[3] > 0.5

    def _move(self):
        if self.control_type == "AI":
            fwd = self.ai_controls["forward"]
            left = self.ai_controls["left"]
            right = self.ai_controls["right"]
            rev = self.ai_controls["reverse"]
        elif self.control_type == "DUMMY":
            # Basic forward movement for NPCs
            fwd = True
            left = False
            right = False
            rev = False
            # --- NPC Smart Logic: Random Lane Changing ---
            import random
            if random.random() < 0.01: # 1% chance every frame to twitch
                if random.random() < 0.5: left = True
                else: right = True    
        else:
            keys = pygame.key.get_pressed()
            fwd = keys[pygame.K_UP]
            left = keys[pygame.K_LEFT]
            right = keys[pygame.K_RIGHT]
            rev = keys[pygame.K_DOWN]

        if fwd: self.speed += self.acceleration
        if rev: self.speed -= self.acceleration
        
        # 2. Limit Speed
        if self.speed > self.max_speed: 
            self.speed = self.max_speed
        if self.speed < -self.max_speed / 2: 
            self.speed = -self.max_speed / 2
        
        # 3. Apply Friction (Slows down naturally)
        if self.speed > 0: 
            self.speed -= self.friction
        elif self.speed < 0: 
            self.speed += self.friction
        if abs(self.speed) < self.friction: 
            self.speed = 0
        
        # 4. Steering Logic (Only turn if the car is moving)
        if self.speed != 0:
        # #     # If moving backwards, steering is reversed (like a real car)
            flip = 1 if self.speed > 0 else -1
            if left: self.angle += 0.03 * flip
            if right: self.angle -= 0.03 * flip

        # 5. Update Position based on Angle
        # We use math.sin and cos to calculate the X and Y components of movement
        self.x -= math.sin(self.angle) * self.speed
        self.y -= math.cos(self.angle) * self.speed

    def save_brain(self, path):
        """Save the PyTorch model weights to a file."""
        torch.save(self.brain.state_dict(), path)

    def load_brain(self, path):
        """Load the PyTorch model weights from a file."""
        self.brain.load_state_dict(torch.load(path))
        self.brain.eval()

    def mutate_brain(self, mutation_rate=0.1):
        """Mutate the PyTorch model weights for genetic algorithm evolution."""
        with torch.no_grad():
            for param in self.brain.parameters():
                noise = torch.randn_like(param) * mutation_rate
                param.add_(noise)

    def draw(self, screen, offset, is_best=False):
        # Only draw sensor rays if not in camera or none mode
        if self.control_type == "AI" and (is_best or self.control_type == "AI") and self.camera_type not in ("camera", "none"):
            self.sensor.draw(screen, offset)

        # Create a surface for the car
        car_surface = pygame.Surface((self.width, self.height), pygame.SRCALPHA)

        # Best car is solid (255 alpha), others are faint (10 alpha)
        alpha = 255 if is_best else 10
        if self.control_type == "DUMMY":
            alpha = 255
        
        # NPCs are Yellow, AI is Blue, Crashed is Red
        if self.damaged:
            color = (200, 0, 0) # Red
        elif self.control_type == "DUMMY":
            color = (255, 200, 0) # Yellow (Traffic)
        else:
            color = (0, 100, 255) # Blue (AI)
        pygame.draw.rect(car_surface, color, (0, 0, self.width, self.height))
        # Draw polygon with alpha for highlighting
        poly_color = (*color, alpha)
        pygame.draw.polygon(screen, poly_color, [(p[0], p[1] + offset) for p in self.polygon])
        
        rotated_car = pygame.transform.rotate(car_surface, math.degrees(self.angle))
        # Apply the offset to the Y coordinate here
        new_rect = rotated_car.get_rect(center=(self.x, self.y + offset))
        screen.blit(rotated_car, new_rect.topleft)

    def _create_polygon(self):
        points = []
        rad = math.hypot(self.width, self.height) / 2
        alpha = math.atan2(self.width, self.height)
        
        # Calculate the 4 corners based on the car's center and angle
        points.append((
            self.x - math.sin(self.angle - alpha) * rad,
            self.y - math.cos(self.angle - alpha) * rad
        ))
        points.append((
            self.x - math.sin(self.angle + alpha) * rad,
            self.y - math.cos(self.angle + alpha) * rad
        ))
        points.append((
            self.x - math.sin(self.angle + math.pi - alpha) * rad,
            self.y - math.cos(self.angle + math.pi - alpha) * rad
        ))
        points.append((
            self.x - math.sin(self.angle + math.pi + alpha) * rad,
            self.y - math.cos(self.angle + math.pi + alpha) * rad
        ))
        return points

    def _assess_damage(self, road_borders, traffic):
        # Check if we hit a wall
        for border in road_borders:
            if self._polygons_intersect(self.polygon, border):
                print(f"[DEBUG] Car hit border at position {self.x}, {self.y}")
                return True
        # Check if we hit another car
        for t in traffic:
            if self._polygons_intersect(self.polygon, t.polygon):
                print(f"[DEBUG] Car hit another car at position {self.x}, {self.y}")
                return True    
        return False

    def _polygons_intersect(self, poly1, poly2):
        # A simple line-intersection check for the polygon and road borders
        for i in range(len(poly1)):
            for j in range(len(poly2) - 1):
                touch = self._get_intersection(
                    poly1[i], 
                    poly1[(i + 1) % len(poly1)], 
                    poly2[j], 
                    poly2[j + 1]
                )
                if touch:
                    return True
        return False

    def _get_intersection(self, A, B, C, D):
        # Standard Line Intersection Formula
        t_top = (D[0] - C[0]) * (A[1] - C[1]) - (D[1] - C[1]) * (A[0] - C[0])
        u_top = (C[1] - A[1]) * (A[0] - B[0]) - (C[0] - A[0]) * (A[1] - B[1])
        bottom = (D[1] - C[1]) * (B[0] - A[0]) - (D[0] - C[0]) * (B[1] - A[1])

        if bottom != 0:
            t = t_top / bottom
            u = u_top / bottom
            if 0 <= t <= 1 and 0 <= u <= 1:
                return {"x": A[0] + (B[0] - A[0]) * t, "y": A[1] + (B[1] - A[1]) * t, "offset": t}
        return None
