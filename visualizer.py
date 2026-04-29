"""
visualizer.py — Real-time neural network visualizer + HUD panels.

Three-column window layout:
  LEFT PANEL  — Minimap Radar (top 50%) + Training Progress (bottom 50%)
  CENTER      — Car / Road simulation (unchanged)
  RIGHT PANEL — Neural Network graph (large, ~70%) + Dashboard (~30%)

Both side panels are approximately the same width as the road section
(left panel is slightly narrower).
"""

import pygame
import torch
import math
import time as _time
from collections import deque

# ---------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------
BG           = (18, 18, 28)
PANEL_BORDER = (55, 55, 75)
TEXT_COLOR    = (210, 218, 230)
MUTED        = (100, 110, 120)
POSITIVE_W   = (70, 140, 255)    # blue — positive weight
NEGATIVE_W   = (255, 70, 70)     # red  — negative weight
NODE_RING    = (140, 150, 170)
LABEL_BG     = (28, 28, 42)

# Graph colours
GRAPH_BG     = (24, 24, 36)

# Minimap colours
MINIMAP_BG      = (16, 18, 26)
MINIMAP_ROAD    = (45, 50, 60)
MINIMAP_AI      = (40, 140, 255)
MINIMAP_BEST    = (0, 255, 200)
MINIMAP_DEAD    = (60, 60, 70)
MINIMAP_TRAFFIC = (255, 180, 40)
MINIMAP_OBS     = (255, 60, 50)

# Training-progress accent colours
TP_ACCENT  = (0, 200, 160)
TP_WARN    = (255, 180, 40)
TP_DANGER  = (255, 55, 40)

OUTPUT_LABELS = ["\u25b2", "\u25c4", "\u25ba", "\u25bc"]   # ▲ ◄ ► ▼
INPUT_LABEL   = "S"


class NNVisualizer:
    """Draws two HUD side-panels: left (radar + training) and right (NN + dashboard)."""

    MAX_HISTORY = 200

    def __init__(self, left_w: int = 420, right_w: int = 480, panel_h: int = 900):
        self.left_w = left_w
        self.right_w = right_w
        self.panel_h = panel_h
        self.left_surface = pygame.Surface((left_w, panel_h), pygame.SRCALPHA)
        self.right_surface = pygame.Surface((right_w, panel_h), pygame.SRCALPHA)

        self._font_sm = None
        self._font_md = None
        self._font_lg = None
        self._font_xs = None
        self._font_xl = None
        self._font_icon = None
        self._font_title = None
        self._initialised = False

        # Fitness history (tracked for training-progress stats)
        self._best_history: deque[float] = deque(maxlen=self.MAX_HISTORY)
        self._avg_history:  deque[float] = deque(maxlen=self.MAX_HISTORY)
        self._last_gen = 0

        # Training-progress tracking
        self._stale_counter = 0
        self._prev_best_fitness = 0.0
        self._phase = "Exploration"
        self._start_time = _time.monotonic()
        self._peak_fitness = 0.0
        self._improvement_history: deque[float] = deque(maxlen=20)

        # Animation tick
        self._tick = 0

    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Reset all training-progress state (call on simulation restart)."""
        self._best_history.clear()
        self._avg_history.clear()
        self._last_gen = 0
        self._stale_counter = 0
        self._prev_best_fitness = 0.0
        self._peak_fitness = 0.0
        self._improvement_history.clear()
        self._phase = "Exploration"
        self._start_time = _time.monotonic()

    # ------------------------------------------------------------------

    def _lazy_init(self):
        """Initialise fonts on first draw (pygame.font must be ready)."""
        pygame.font.init()
        self._font_xs    = pygame.font.SysFont("consolas", 13)
        self._font_sm    = pygame.font.SysFont("consolas", 15)
        self._font_md    = pygame.font.SysFont("consolas", 17, bold=True)
        self._font_lg    = pygame.font.SysFont("consolas", 22, bold=True)
        self._font_xl    = pygame.font.SysFont("consolas", 28, bold=True)
        self._font_title = pygame.font.SysFont("consolas", 26, bold=True)
        self._font_icon  = pygame.font.SysFont("consolas", 20, bold=True)
        self._initialised = True

    # ------------------------------------------------------------------
    # Public — record fitness at end-of-generation
    # ------------------------------------------------------------------

    def record_generation(self, best_fitness: float, avg_fitness: float):
        """Call once per generation (after GA selection) to log fitness."""
        self._best_history.append(best_fitness)
        self._avg_history.append(avg_fitness)

        improvement = best_fitness - self._prev_best_fitness
        self._improvement_history.append(improvement)
        if best_fitness > self._peak_fitness:
            self._peak_fitness = best_fitness
            self._stale_counter = 0
        else:
            self._stale_counter += 1
        self._prev_best_fitness = best_fitness

        n = len(self._best_history)
        if n < 5:
            self._phase = "Warm-up"
        elif self._stale_counter > 10:
            self._phase = "Stagnant"
        elif self._stale_counter > 5:
            self._phase = "Plateau"
        elif improvement > 0:
            self._phase = "Improving"
        else:
            self._phase = "Exploration"

    # ------------------------------------------------------------------
    # Public — main draw  (returns left_surface, right_surface)
    # ----------------------------------------------------------------------------------------

    def draw(self, brain, sensor_values: list[float], outputs: list[float],
             gen: int, fitness: float, speed: float, alive: int, total: int,
             best_dist: float,
             input_labels: list[str] | None = None,
             cars: list | None = None,
             traffic: list | None = None,
             obstacles: list | None = None,
             road=None,
             camera_y: float = 0.0,
             mutation_rate: float = 0.15,
             selection_pct: float = 0.15,
             fps: float = 0.0,
             population: int = 100,
             top_k: int = 15,
             obstacle_freq: float = 0.01,
             gen_frame: int = 0,
             gen_timeout: int = 900,
             network_arch: str = ""):
        """
        Render both side panels and return (left_surface, right_surface).

        LEFT panel:  Radar (top 50%)  + Training Progress (bottom 50%)
        RIGHT panel: Neural Network (~68%) + Dashboard (~32%)
        """
        if not self._initialised:
            self._lazy_init()

        self._tick += 1

        # Auto-record generation change (fallback)
        if gen > self._last_gen:
            if len(self._best_history) < gen:
                avg_f = 0.0
                if cars:
                    fits = [c.get_fitness() for c in cars]
                    avg_f = sum(fits) / len(fits) if fits else 0.0
                self.record_generation(fitness, avg_f)
            self._last_gen = gen

        # ── RIGHT PANEL — Neural Network + Dashboard ─────────────────
        self.right_surface.fill(BG)
        rw = self.right_w
        ph = self.panel_h

        nn_h = int(ph * 0.68)
        dash_y = nn_h + 4

        if brain is not None:
            layer_sizes, weights, biases = self._extract_topology(brain)
            activations = self._compute_activations(sensor_values, weights, biases)
            self._draw_network(self.right_surface, layer_sizes, weights,
                               activations, nn_h, rw, input_labels=input_labels)
        else:
            title = self._font_title.render("Neural Network", True, TEXT_COLOR)
            self.right_surface.blit(title, (rw // 2 - title.get_width() // 2, 10))
            msg = self._font_lg.render("-- CRASHED --", True, MUTED)
            self.right_surface.blit(msg, (rw // 2 - msg.get_width() // 2, nn_h // 2))

        self._draw_dashboard(self.right_surface, dash_y, rw, ph - dash_y,
                             gen, fitness, speed, alive, total,
                             best_dist, outputs)

        pygame.draw.line(self.right_surface, PANEL_BORDER, (0, 0), (0, ph), 2)

        # ── LEFT PANEL — Radar + Training ────────────────────────────
        self.left_surface.fill(BG)
        lw = self.left_w
        half_h = ph // 2

        self._draw_minimap(self.left_surface, 0, 0, lw, half_h - 2,
                           cars or [], traffic or [], obstacles or [],
                           road, camera_y)

        self._draw_training_progress(
            self.left_surface, 0, half_h + 2, lw, half_h - 2,
            gen, fitness, alive, total,
            mutation_rate, selection_pct, fps,
            population=population, top_k=top_k,
            obstacle_freq=obstacle_freq,
            gen_frame=gen_frame, gen_timeout=gen_timeout,
            network_arch=network_arch)

        pygame.draw.line(self.left_surface, PANEL_BORDER,
                         (lw - 1, 0), (lw - 1, ph), 2)

        return self.left_surface, self.right_surface

    # ==================================================================
    # Network topology helpers
    # ==================================================================

    @staticmethod
    def _extract_topology(brain):
        layer_sizes = [brain.sensor_count]
        weights, biases = [], []
        for layer in brain.layers:
            w = layer.weight.data
            b = layer.bias.data
            layer_sizes.append(w.shape[0])
            weights.append(w)
            biases.append(b)
        return layer_sizes, weights, biases

    @staticmethod
    def _compute_activations(sensor_values, weights, biases):
        x = torch.tensor(sensor_values, dtype=torch.float32)
        activations = [x.tolist()]
        for i, (w, b) in enumerate(zip(weights, biases)):
            x = w @ x + b
            x = torch.relu(x) if i < len(weights) - 1 else torch.sigmoid(x)
            activations.append(x.tolist())
        return activations

    # ==================================================================
    # Neural Network Graph  (draws onto *surf*)
    # ==================================================================

    def _draw_network(self, surf, layer_sizes, weights, activations,
                      graph_h, panel_w, input_labels: list[str] | None = None):
        n_layers = len(layer_sizes)

        margin_x = 44
        margin_y = 52
        usable_w = panel_w - 2 * margin_x
        usable_h = graph_h - 2 * margin_y

        if n_layers == 1:
            xs = [panel_w // 2]
        else:
            xs = [int(margin_x + i * usable_w / (n_layers - 1))
                  for i in range(n_layers)]

        max_nodes = max(layer_sizes)
        node_radius = max(10, min(22, int(usable_h / (max_nodes * 2.5))))

        node_positions = []
        for li, size in enumerate(layer_sizes):
            if size == 1:
                ys = [margin_y + usable_h // 2]
            else:
                spacing = min(usable_h / (size - 1), node_radius * 3.8)
                total_h = spacing * (size - 1)
                start_y = margin_y + (usable_h - total_h) / 2
                ys = [int(start_y + j * spacing) for j in range(size)]
            node_positions.append([(xs[li], y) for y in ys])

        # Edges
        for li in range(len(weights)):
            w = weights[li]
            w_max = w.abs().max().item() + 1e-8
            src = node_positions[li]
            dst = node_positions[li + 1]
            for di in range(w.shape[0]):
                for si in range(w.shape[1]):
                    val = w[di, si].item()
                    intensity = abs(val) / w_max
                    if intensity < 0.05:
                        continue
                    color = self._weight_color(val, intensity)
                    thickness = max(1, int(intensity * 4))
                    pygame.draw.line(surf, color, src[si], dst[di], thickness)

        # Nodes
        for li, nodes in enumerate(node_positions):
            for ni, (nx, ny) in enumerate(nodes):
                act = activations[li][ni] if ni < len(activations[li]) else 0
                a = max(0.0, min(1.0, float(act)))

                fill = (int(30 + a * 40), int(40 + a * 200), int(60 + a * 80))
                pygame.draw.circle(surf, fill, (nx, ny), node_radius)
                pygame.draw.circle(surf, NODE_RING, (nx, ny), node_radius, 1)

                if li == 0:
                    label_text = f"{INPUT_LABEL}{ni}"
                    label_color = MUTED
                    if input_labels is not None and ni < len(input_labels):
                        label_text = input_labels[ni]
                        if label_text == "Ln":
                            label_color = (100, 200, 255)
                        elif label_text == "Sp":
                            label_color = (255, 200, 80)
                        elif label_text == "Lt":
                            label_color = (255, 170, 80)
                        elif label_text == "Rd":
                            label_color = (255, 90, 90)
                    lbl = self._font_sm.render(label_text, True, label_color)
                    surf.blit(lbl, (nx - lbl.get_width() - node_radius - 6, ny - 8))
                elif li == n_layers - 1 and ni < len(OUTPUT_LABELS):
                    lbl = self._font_md.render(OUTPUT_LABELS[ni], True, TEXT_COLOR)
                    surf.blit(lbl, (nx + node_radius + 6, ny - 9))
                    if a > 0.5:
                        pygame.draw.circle(surf, (0, 255, 100), (nx, ny),
                                           node_radius + 4, 2)

        # Title
        title = self._font_title.render("Neural Network", True, TEXT_COLOR)
        surf.blit(title, (panel_w // 2 - title.get_width() // 2, 8))

        # Layer labels
        names = (["Input"] +
                 [f"Hidden {i+1}" for i in range(n_layers - 2)] +
                 ["Output"])
        for li, name in enumerate(names):
            lbl = self._font_sm.render(name, True, MUTED)
            surf.blit(lbl, (xs[li] - lbl.get_width() // 2, graph_h - 20))

    # ==================================================================
    # Dashboard  (right panel, bottom)
    # ==================================================================

    def _draw_dashboard(self, surf, y0, panel_w, height,
                        gen, fitness, speed, alive, total,
                        best_dist, outputs):
        box = pygame.Rect(8, y0, panel_w - 16, height - 6)
        pygame.draw.rect(surf, LABEL_BG, box, border_radius=8)
        pygame.draw.rect(surf, PANEL_BORDER, box, 1, border_radius=8)

        xp = 18
        xr = panel_w - 18
        y = y0 + 10

        title = self._font_lg.render("Dashboard", True, TEXT_COLOR)
        surf.blit(title, (panel_w // 2 - title.get_width() // 2, y))
        y += 32

        for label, value in [("Gen", f"{gen}"),
                              ("Fitness", f"{fitness:.1f}"),
                              ("Distance", f"{best_dist:.0f} px"),
                              ("Speed", f"{speed:.2f}"),
                              ("Alive", f"{alive}/{total}")]:
            surf.blit(self._font_sm.render(f"{label}:", True, MUTED), (xp, y))
            v = self._font_sm.render(value, True, TEXT_COLOR)
            surf.blit(v, (xr - v.get_width(), y))
            y += 22

        # Alive bar
        if total > 0:
            pct = alive / total
            bw = xr - xp
            pygame.draw.rect(surf, (50, 50, 60),
                             pygame.Rect(xp, y, bw, 12), border_radius=5)
            fw = int(pct * bw)
            if fw > 0:
                col = ((0, 200, 80) if pct > 0.5 else
                       (220, 180, 30) if pct > 0.2 else (220, 50, 30))
                pygame.draw.rect(surf, col,
                                 pygame.Rect(xp, y, fw, 12), border_radius=5)
            lbl = self._font_xs.render(f"{pct*100:.0f}% alive", True, MUTED)
            surf.blit(lbl, (panel_w // 2 - lbl.get_width() // 2, y + 14))
        y += 30

        pygame.draw.line(surf, PANEL_BORDER, (xp, y), (xr, y), 1)
        y += 8

        surf.blit(self._font_sm.render("Controls:", True, MUTED), (xp, y))
        y += 24

        bar_w = xr - xp - 110
        for name, val in [("\u25b2 Fwd", outputs[0] if len(outputs) > 0 else 0),
                           ("\u25c4 L",   outputs[1] if len(outputs) > 1 else 0),
                           ("\u25ba R",   outputs[2] if len(outputs) > 2 else 0),
                           ("\u25bc Rev", outputs[3] if len(outputs) > 3 else 0)]:
            vf = max(0.0, min(1.0, float(val)))
            active = vf > 0.5
            surf.blit(self._font_sm.render(name, True,
                      (0, 255, 120) if active else MUTED), (xp, y))

            bx = xp + 78
            pygame.draw.rect(surf, (50, 50, 60),
                             pygame.Rect(bx, y + 2, bar_w, 16), border_radius=4)
            fw = int(vf * bar_w)
            if fw > 0:
                pygame.draw.rect(surf,
                    (0, 220, 100) if active else (80, 100, 120),
                    pygame.Rect(bx, y + 2, fw, 16), border_radius=4)
            surf.blit(self._font_xs.render(f"{vf*100:.0f}%", True, TEXT_COLOR),
                      (bx + bar_w + 6, y + 2))
            y += 24

        y += 4
        pygame.draw.line(surf, PANEL_BORDER, (xp, y), (xr, y), 1)
        y += 8
        hints = self._font_xs.render("R=Reset  S=Save  F=Fast  Q=Quit", True, MUTED)
        surf.blit(hints, (panel_w // 2 - hints.get_width() // 2, y))

    # ==================================================================
    # Minimap Radar  (left panel, top half)
    # ==================================================================

    def _draw_minimap(self, surf, x0, y0, width, height,
                      cars, traffic, obstacles, road, camera_y):
        pad = 8
        mx = x0 + pad
        mw = width - 2 * pad
        my = y0 + 32
        mh = height - 40

        box = pygame.Rect(x0 + pad - 2, y0, width - 2 * pad + 4, height)
        pygame.draw.rect(surf, MINIMAP_BG, box, border_radius=6)
        pygame.draw.rect(surf, PANEL_BORDER, box, 1, border_radius=6)

        title = self._font_lg.render("Radar", True, TEXT_COLOR)
        surf.blit(title, (x0 + width // 2 - title.get_width() // 2, y0 + 6))

        if not road:
            return

        span = 2000.0
        w_top = camera_y - span * 0.65
        w_bot = camera_y + span * 0.35
        rl, rr = road.left, road.right
        rw = rr - rl

        def w2m(wx, wy):
            rx = (wx - rl) / rw
            px = mx + 10 + int(rx * (mw - 20))
            ry = (wy - w_top) / (w_bot - w_top)
            py = my + int(ry * mh)
            return px, py

        # Road
        r1, _ = w2m(rl, 0)
        r2, _ = w2m(rr, 0)
        pygame.draw.rect(surf, MINIMAP_ROAD, pygame.Rect(r1, my, r2 - r1, mh))

        # Lanes
        for li in range(1, road.lane_count):
            lx_w = rl + li * (rw / road.lane_count)
            lmx, _ = w2m(lx_w, 0)
            for dy in range(my, my + mh, 8):
                pygame.draw.line(surf, (70, 75, 85),
                                 (lmx, dy), (lmx, min(dy + 4, my + mh)), 1)

        # Camera line
        _, cmy = w2m(0, camera_y)
        if my <= cmy <= my + mh:
            pygame.draw.line(surf, (80, 90, 110), (mx, cmy), (mx + mw, cmy), 1)

        # Obstacles
        for o in obstacles:
            ox, oy = w2m(o["x"], o["y"])
            if my - 4 <= oy <= my + mh + 4:
                pygame.draw.rect(surf, MINIMAP_OBS, (ox - 4, oy - 3, 8, 6))

        # Traffic
        for t in traffic:
            tx, ty = w2m(t.x, t.y)
            if my - 4 <= ty <= my + mh + 4:
                pygame.draw.circle(surf, MINIMAP_TRAFFIC, (tx, ty), 3)

        # AI cars
        best = None
        if cars:
            alive_c = [c for c in cars if not c.damaged]
            if alive_c:
                best = min(alive_c, key=lambda c: c.y)

        for c in (cars or []):
            cx, cy = w2m(c.x, c.y)
            if my - 4 <= cy <= my + mh + 4:
                if c is best:
                    pygame.draw.circle(surf, MINIMAP_BEST, (cx, cy), 5)
                    pygame.draw.circle(surf, (0, 255, 200), (cx, cy), 7, 1)
                elif c.damaged:
                    pygame.draw.circle(surf, MINIMAP_DEAD, (cx, cy), 2)
                else:
                    pygame.draw.circle(surf, MINIMAP_AI, (cx, cy), 3)

        pygame.draw.rect(surf, PANEL_BORDER, (mx, my, mw, mh), 1, border_radius=2)

    # ==================================================================
    # Training Progress  (left panel, bottom half)
    # ==================================================================

    def _draw_training_progress(self, surf, x0, y0, width, height,
                                gen, fitness, alive, total,
                                mutation_rate, selection_pct, fps,
                                population=100, top_k=15,
                                obstacle_freq=0.01, gen_frame=0,
                                gen_timeout=900, network_arch=""):
        pad = 8
        box = pygame.Rect(x0 + pad - 2, y0, width - 2 * pad + 4, height)
        pygame.draw.rect(surf, LABEL_BG, box, border_radius=6)
        pygame.draw.rect(surf, PANEL_BORDER, box, 1, border_radius=6)

        ix = x0 + pad + 6
        iw = width - 2 * pad - 12
        cx = x0 + width // 2
        y = y0 + 6

        title = self._font_lg.render("Training Progress", True, TEXT_COLOR)
        surf.blit(title, (cx - title.get_width() // 2, y))
        y += 30

        # Phase
        phase_cols = {
            "Warm-up":    (120, 160, 255),
            "Exploration": (100, 200, 255),
            "Improving":  (0, 230, 120),
            "Plateau":    TP_WARN,
            "Stagnant":   TP_DANGER,
        }
        pc = phase_cols.get(self._phase, MUTED)
        dp = 0.5 + 0.5 * math.sin(self._tick * 0.1)
        pygame.draw.circle(surf, pc, (ix + 6, y + 9), int(4 + dp * 3))
        surf.blit(self._font_md.render(self._phase, True, pc), (ix + 18, y))
        y += 26

        # Stats
        el = _time.monotonic() - self._start_time
        m, s = int(el // 60), int(el % 60)

        rows = [
            ("Population",  f"{population}"),
            ("Top-K",       f"{top_k}"),
            ("Mutation",    f"{mutation_rate:.0%}"),
            ("Selection",   f"{selection_pct:.0%}"),
            ("Obs Freq",    f"{obstacle_freq:.2%}"),
            ("Stale",       f"{self._stale_counter} gen"),
            ("Peak",        f"{self._peak_fitness:.0f}"),
            ("Time",        f"{m}m {s:02d}s"),
        ]
        if fps > 0:
            rows.append(("FPS", f"{fps:.0f}"))
        if network_arch:
            rows.append(("Arch", f"{network_arch}"))
        if gen_timeout > 0:
            pct_el = min(1.0, gen_frame / gen_timeout)
            rows.append(("Timer", f"{gen_frame}/{gen_timeout}"))
        else:
            pct_el = 0.0

        for label, value in rows:
            surf.blit(self._font_sm.render(f"{label}:", True, MUTED), (ix, y))
            v = self._font_sm.render(value, True, TEXT_COLOR)
            surf.blit(v, (ix + iw - v.get_width(), y))
            y += 20

        y += 8
        bar_h = 10

        # Mutation bar
        pygame.draw.rect(surf, (40, 40, 55),
                         pygame.Rect(ix, y, iw, bar_h), border_radius=4)
        mf = max(0.0, min(1.0, mutation_rate / 0.5))
        fw = int(mf * iw)
        if fw > 0:
            col = ((0, 200, 100) if mutation_rate < 0.1 else
                   TP_WARN if mutation_rate < 0.25 else TP_DANGER)
            pygame.draw.rect(surf, col,
                             pygame.Rect(ix, y, fw, bar_h), border_radius=4)
        lbl = self._font_xs.render("mutation", True, MUTED)
        surf.blit(lbl, (ix + iw // 2 - lbl.get_width() // 2, y + bar_h + 2))
        y += bar_h + 22

        # Stagnation bar
        sp = min(1.0, self._stale_counter / 15.0)
        pygame.draw.rect(surf, (40, 40, 55),
                         pygame.Rect(ix, y, iw, bar_h), border_radius=4)
        sf = int(sp * iw)
        if sf > 0:
            col = ((0, 200, 100) if sp < 0.33 else TP_WARN if sp < 0.66 else TP_DANGER)
            pygame.draw.rect(surf, col,
                             pygame.Rect(ix, y, sf, bar_h), border_radius=4)
        lbl = self._font_xs.render("stagnation", True, MUTED)
        surf.blit(lbl, (ix + iw // 2 - lbl.get_width() // 2, y + bar_h + 2))
        y += bar_h + 22

        # Gen timer bar
        if gen_timeout > 0:
            pygame.draw.rect(surf, (40, 40, 55),
                             pygame.Rect(ix, y, iw, bar_h), border_radius=4)
            tf = int(pct_el * iw)
            if tf > 0:
                col = ((0, 200, 100) if pct_el < 0.5 else
                       TP_WARN if pct_el < 0.8 else TP_DANGER)
                pygame.draw.rect(surf, col,
                                 pygame.Rect(ix, y, tf, bar_h), border_radius=4)
            lbl = self._font_xs.render("gen timer", True, MUTED)
            surf.blit(lbl, (ix + iw // 2 - lbl.get_width() // 2, y + bar_h + 2))
            y += bar_h + 22

        # Hints
        if y + 18 < y0 + height:
            hints = self._font_xs.render("R Reset  S Save  F Fast  Q Quit", True, MUTED)
            surf.blit(hints, (cx - hints.get_width() // 2, y0 + height - 20))

    # ==================================================================
    # Helpers
    # ==================================================================

    @staticmethod
    def _weight_color(value: float, intensity: float) -> tuple:
        alpha = int(40 + intensity * 180)
        if value >= 0:
            return (POSITIVE_W[0], POSITIVE_W[1], POSITIVE_W[2], min(255, alpha))
        else:
            return (NEGATIVE_W[0], NEGATIVE_W[1], NEGATIVE_W[2], min(255, alpha))
