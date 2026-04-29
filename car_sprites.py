"""
car_sprites.py — Top-down car sprites for the simulation.

Provides two sprite styles:
  * Lambo-style (AI cars) — realistic top-down Lamborghini Aventador rendered
    with detailed pixel shading for authentic proportions at 40×70 px.
  * Sedan-style (traffic / DUMMY cars) — softer yellow/amber NPC.
  * Damaged variant — red overlay with crack marks.

All sprites match the Car hitbox size (default 40×70) and are SRCALPHA-transparent.
"""

import pygame


# ---------------------------------------------------------------------------
# Lambo sprite — pixel-shaded realism
# ---------------------------------------------------------------------------

def _lambo(w: int, h: int, body_color: tuple, accent: tuple) -> pygame.Surface:
    """Draw a photorealistic-style Lamborghini Aventador (top-down, 40×70).

    Uses layered shapes with per-pixel highlights to simulate 3D curvature
    and metallic paint at small scale.
    """
    surf = pygame.Surface((w, h), pygame.SRCALPHA)
    cx = w // 2

    # Colour palette derived from body
    dark = tuple(max(0, c - 60) for c in body_color)
    darker = tuple(max(0, c - 100) for c in body_color)
    highlight = tuple(min(255, c + 50) for c in body_color)
    bright_hl = tuple(min(255, c + 90) for c in body_color)
    glass = (20, 24, 38)
    glass_hl = (45, 55, 75)
    chrome = (185, 195, 205)
    shadow = (15, 15, 20)

    # ── 1. Main body silhouette ───────────────────────────────────────
    body = [
        (cx, 1),                              # needle nose tip
        (cx + 4, int(h * 0.04)),
        (cx + 9, int(h * 0.09)),
        (w - 5, int(h * 0.14)),              # front fender
        (w - 3, int(h * 0.20)),              # front shoulder
        (w - 2, int(h * 0.28)),              # widest front
        (w - 3, int(h * 0.38)),              # door indent
        (w - 2, int(h * 0.48)),              # waist
        (w - 1, int(h * 0.58)),              # hip flare
        (w - 1, int(h * 0.72)),              # widest rear
        (w - 2, int(h * 0.82)),              # haunch taper
        (w - 4, int(h * 0.91)),              # rear cutoff
        (w - 6, h - 1),                      # diffuser R
        (6, h - 1),                           # diffuser L
        (4, int(h * 0.91)),
        (2, int(h * 0.82)),
        (1, int(h * 0.72)),
        (1, int(h * 0.58)),
        (2, int(h * 0.48)),
        (3, int(h * 0.38)),
        (2, int(h * 0.28)),
        (3, int(h * 0.20)),
        (5, int(h * 0.14)),
        (cx - 9, int(h * 0.09)),
        (cx - 4, int(h * 0.04)),
    ]
    pygame.draw.polygon(surf, body_color, body)

    # ── 2. Body-side gradient strips (simulate 3D curvature) ──────────
    for dy in range(int(h * 0.16), int(h * 0.80)):
        frac = (dy - h * 0.16) / (h * 0.64)
        intensity = int(30 * max(0, 1 - abs(frac - 0.3) * 2))
        if intensity > 0:
            c = tuple(min(255, body_color[i] + intensity) for i in range(3))
            surf.set_at((3, dy), (*c, 200))
            surf.set_at((w - 4, dy), (*c, 200))

    # ── 3. Character creases (shoulder-to-haunch panel lines) ─────────
    pygame.draw.line(surf, dark, (5, int(h * 0.15)), (2, int(h * 0.80)), 1)
    pygame.draw.line(surf, dark, (w - 5, int(h * 0.15)), (w - 2, int(h * 0.80)), 1)
    pygame.draw.line(surf, highlight, (6, int(h * 0.16)), (4, int(h * 0.30)), 1)
    pygame.draw.line(surf, highlight, (w - 6, int(h * 0.16)), (w - 4, int(h * 0.30)), 1)

    # ── 4. Hood sculpt (V-shaped with central ridge) ──────────────────
    hood = [
        (cx, 3),
        (cx + 11, int(h * 0.12)),
        (cx + 7, int(h * 0.19)),
        (cx, int(h * 0.16)),
        (cx - 7, int(h * 0.19)),
        (cx - 11, int(h * 0.12)),
    ]
    pygame.draw.polygon(surf, dark, hood)
    pygame.draw.line(surf, darker, (cx, 4), (cx, int(h * 0.16)), 1)
    pygame.draw.line(surf, bright_hl, (cx + 1, 5), (cx + 1, int(h * 0.14)), 1)

    # ── 5. Y-headlights (Lambo signature) ─────────────────────────────
    hl_w = (230, 245, 255)
    hl_d = (180, 210, 240)
    pygame.draw.line(surf, hl_w, (cx - 3, 4), (cx - 9, int(h * 0.09)), 2)
    pygame.draw.line(surf, hl_d, (cx - 9, int(h * 0.09)), (5, int(h * 0.13)), 2)
    pygame.draw.line(surf, hl_d, (cx - 9, int(h * 0.09)), (cx - 5, int(h * 0.13)), 1)
    pygame.draw.line(surf, hl_w, (cx + 3, 4), (cx + 9, int(h * 0.09)), 2)
    pygame.draw.line(surf, hl_d, (cx + 9, int(h * 0.09)), (w - 5, int(h * 0.13)), 2)
    pygame.draw.line(surf, hl_d, (cx + 9, int(h * 0.09)), (cx + 5, int(h * 0.13)), 1)
    pygame.draw.circle(surf, (210, 235, 255), (cx - 2, 3), 1)
    pygame.draw.circle(surf, (210, 235, 255), (cx + 2, 3), 1)

    # ── 6. Front splitter ─────────────────────────────────────────────
    pygame.draw.line(surf, shadow, (6, int(h * 0.13)), (w - 6, int(h * 0.13)), 1)

    # ── 7. Windshield (angular, dark, with reflection) ────────────────
    ws_t = int(h * 0.20)
    ws_b = int(h * 0.34)
    windshield = [(cx - 10, ws_t), (cx + 10, ws_t),
                  (cx + 14, ws_b), (cx - 14, ws_b)]
    pygame.draw.polygon(surf, glass, windshield)
    pygame.draw.lines(surf, glass_hl, True, windshield, 1)
    pygame.draw.line(surf, (35, 40, 55), (cx - 3, ws_t + 2), (cx + 3, ws_b - 2), 1)

    # ── 8. Roof / cabin ──────────────────────────────────────────────
    r_t = int(h * 0.34)
    r_b = int(h * 0.46)
    roof = [(cx - 13, r_t), (cx + 13, r_t), (cx + 12, r_b), (cx - 12, r_b)]
    pygame.draw.polygon(surf, darker, roof)
    pygame.draw.line(surf, dark, (cx, r_t + 1), (cx, r_b - 1), 1)

    # ── 9. Flying buttress pillars ────────────────────────────────────
    by1 = int(h * 0.46)
    by2 = int(h * 0.54)
    pygame.draw.polygon(surf, dark,
                        [(cx - 12, by1), (cx - 8, by1), (cx - 6, by2), (cx - 11, by2)])
    pygame.draw.polygon(surf, dark,
                        [(cx + 8, by1), (cx + 12, by1), (cx + 11, by2), (cx + 6, by2)])

    # ── 10. Engine bay window (hexagonal) ─────────────────────────────
    e_t = int(h * 0.48)
    e_m = int(h * 0.54)
    e_b = int(h * 0.61)
    eb = [(cx - 8, e_t), (cx + 8, e_t), (cx + 11, e_m),
          (cx + 8, e_b), (cx - 8, e_b), (cx - 11, e_m)]
    pygame.draw.polygon(surf, glass, eb)
    pygame.draw.polygon(surf, glass_hl, eb, 1)
    for ly in range(e_t + 3, e_b - 1, 3):
        pygame.draw.line(surf, (30, 32, 42), (cx - 6, ly), (cx + 6, ly), 1)

    # ── 11. Side air intakes ──────────────────────────────────────────
    sy = int(h * 0.38)
    pygame.draw.polygon(surf, shadow,
                        [(1, sy - 2), (7, sy - 5), (7, sy + 6), (1, sy + 4)])
    pygame.draw.line(surf, accent, (1, sy - 2), (7, sy - 5), 1)
    pygame.draw.polygon(surf, shadow,
                        [(w - 1, sy - 2), (w - 7, sy - 5), (w - 7, sy + 6), (w - 1, sy + 4)])
    pygame.draw.line(surf, accent, (w - 1, sy - 2), (w - 7, sy - 5), 1)

    # ── 12. Rear haunch flares (wide fenders — 3D bulge) ──────────────
    for dy in range(int(h * 0.64), int(h * 0.78)):
        frac = (dy - h * 0.64) / (h * 0.14)
        bulge = int(20 * max(0, 0.5 - abs(frac - 0.5)))
        if bulge > 0:
            c = tuple(min(255, body_color[i] + bulge) for i in range(3))
            surf.set_at((1, dy), (*c, 220))
            surf.set_at((2, dy), (*c, 160))
            surf.set_at((w - 2, dy), (*c, 220))
            surf.set_at((w - 3, dy), (*c, 160))

    # ── 13. Rear deck panel line + spine ──────────────────────────────
    pygame.draw.line(surf, dark, (cx - 13, int(h * 0.62)), (cx + 13, int(h * 0.62)), 1)
    pygame.draw.line(surf, darker, (cx, int(h * 0.62)), (cx, int(h * 0.76)), 1)

    # ── 14. Full-width tail-light bar ─────────────────────────────────
    tl_y = int(h * 0.83)
    pygame.draw.rect(surf, (255, 10, 10), (4, tl_y, w - 8, 4))
    pygame.draw.line(surf, darker, (cx - 2, tl_y), (cx + 2, tl_y + 3), 1)
    pygame.draw.rect(surf, (255, 130, 20), (4, tl_y, 4, 4))
    pygame.draw.rect(surf, (255, 130, 20), (w - 8, tl_y, 4, 4))

    # ── 15. Rear diffuser (aggressive, finned) ───────────────────────
    d_y = int(h * 0.88)
    diffuser = [(5, d_y), (w - 5, d_y), (w - 4, h - 1), (4, h - 1)]
    pygame.draw.polygon(surf, (10, 10, 16), diffuser)
    for fx in range(7, w - 7, 3):
        pygame.draw.line(surf, (50, 50, 58), (fx, d_y + 1), (fx, h - 2), 1)
    for ex in [9, 15, w - 15, w - 9]:
        pygame.draw.circle(surf, (65, 65, 70), (ex, h - 3), 2)
        pygame.draw.circle(surf, (35, 35, 42), (ex, h - 3), 1)

    # ── 16. Rear bumper + outline ─────────────────────────────────────
    pygame.draw.line(surf, chrome, (6, h - 1), (w - 6, h - 1), 1)
    pygame.draw.polygon(surf, accent, body, 1)

    # ── 17. Hood ambient highlight (light source from above-front) ────
    for dy in range(int(h * 0.04), int(h * 0.25)):
        for dx in range(cx - 6, cx + 7):
            px = surf.get_at((dx, dy))
            if px.a > 0:
                frac = 1.0 - abs(dx - cx) / 7.0
                v = int(frac * 18 * (1 - (dy - h * 0.04) / (h * 0.21)))
                if v > 0:
                    surf.set_at((dx, dy), (
                        min(255, px.r + v), min(255, px.g + v),
                        min(255, px.b + v), px.a))

    return surf


# ---------------------------------------------------------------------------
# Sedan sprite (traffic NPC)
# ---------------------------------------------------------------------------

def _sedan(w: int, h: int, body_color: tuple, accent: tuple) -> pygame.Surface:
    """Draw a detailed sedan / taxi style car (top-down view) with mirrors,
    door lines, roof rack hint, and chrome trim — much more recognizable
    as a real car on the road."""
    surf = pygame.Surface((w, h), pygame.SRCALPHA)
    cx = w // 2

    dark = tuple(max(0, c - 50) for c in body_color)
    highlight = tuple(min(255, c + 40) for c in body_color)
    glass = (25, 28, 40)
    glass_hl = (50, 58, 75)
    chrome = (180, 190, 200)
    shadow = (15, 15, 20)

    # ── 1. Body silhouette (slightly rounded sedan shape) ─────────────
    body = [
        (cx - 5, 3), (cx + 5, 3),
        (w - 5, int(h * 0.10)),
        (w - 3, int(h * 0.20)),
        (w - 2, int(h * 0.40)),
        (w - 2, int(h * 0.60)),
        (w - 3, int(h * 0.80)),
        (w - 5, int(h * 0.92)),
        (w - 6, h - 2),
        (6, h - 2),
        (5, int(h * 0.92)),
        (3, int(h * 0.80)),
        (2, int(h * 0.60)),
        (2, int(h * 0.40)),
        (3, int(h * 0.20)),
        (5, int(h * 0.10)),
    ]
    pygame.draw.polygon(surf, body_color, body)

    # ── 2. Body-side gradient (3D curvature) ──────────────────────────
    for dy in range(int(h * 0.12), int(h * 0.88)):
        frac = (dy - h * 0.12) / (h * 0.76)
        intensity = int(20 * max(0, 1 - abs(frac - 0.4) * 2.5))
        if intensity > 0:
            c = tuple(min(255, body_color[i] + intensity) for i in range(3))
            surf.set_at((3, dy), (*c, 180))
            surf.set_at((w - 4, dy), (*c, 180))

    # ── 3. Hood area ──────────────────────────────────────────────────
    hood = [(cx - 8, int(h * 0.08)), (cx + 8, int(h * 0.08)),
            (cx + 12, int(h * 0.18)), (cx - 12, int(h * 0.18))]
    pygame.draw.polygon(surf, dark, hood)
    # Hood center crease
    pygame.draw.line(surf, highlight, (cx, int(h * 0.06)), (cx, int(h * 0.17)), 1)

    # ── 4. Headlights (warm white, wider) ─────────────────────────────
    pygame.draw.rect(surf, (255, 245, 200), (cx - 10, 4, 5, 3), border_radius=1)
    pygame.draw.rect(surf, (255, 245, 200), (cx + 5, 4, 5, 3), border_radius=1)
    # DRL strip
    pygame.draw.line(surf, (200, 220, 255), (cx - 11, 7), (cx - 6, 7), 1)
    pygame.draw.line(surf, (200, 220, 255), (cx + 6, 7), (cx + 11, 7), 1)

    # ── 5. Front grille ──────────────────────────────────────────────
    pygame.draw.rect(surf, (40, 40, 45), (cx - 7, int(h * 0.06), 14, 3), border_radius=1)
    pygame.draw.line(surf, chrome, (cx - 7, int(h * 0.06)), (cx + 7, int(h * 0.06)), 1)

    # ── 6. Windshield (with reflection line) ──────────────────────────
    ws_top, ws_bot = int(h * 0.18), int(h * 0.34)
    windshield = [(cx - 10, ws_top), (cx + 10, ws_top),
                  (cx + 13, ws_bot), (cx - 13, ws_bot)]
    pygame.draw.polygon(surf, glass, windshield)
    pygame.draw.lines(surf, glass_hl, True, windshield, 1)
    # Reflection diagonal
    pygame.draw.line(surf, (55, 65, 85),
                     (cx - 4, ws_top + 2), (cx + 6, ws_bot - 3), 1)

    # ── 7. Roof (with subtle ridge) ──────────────────────────────────
    r_t = int(h * 0.34)
    r_b = int(h * 0.52)
    roof = [(cx - 12, r_t), (cx + 12, r_t), (cx + 11, r_b), (cx - 11, r_b)]
    pygame.draw.polygon(surf, dark, roof)
    pygame.draw.line(surf, highlight, (cx, r_t + 2), (cx, r_b - 2), 1)

    # ── 8. Side windows ──────────────────────────────────────────────
    # Left window
    sw_t, sw_b = int(h * 0.20), int(h * 0.50)
    pygame.draw.polygon(surf, glass, [
        (2, sw_t + 4), (5, sw_t), (5, sw_b), (2, sw_b - 2)])
    # Right window
    pygame.draw.polygon(surf, glass, [
        (w - 2, sw_t + 4), (w - 5, sw_t), (w - 5, sw_b), (w - 2, sw_b - 2)])

    # ── 9. Door line ─────────────────────────────────────────────────
    door_y = int(h * 0.38)
    pygame.draw.line(surf, dark, (3, door_y), (5, int(h * 0.18)), 1)
    pygame.draw.line(surf, dark, (w - 3, door_y), (w - 5, int(h * 0.18)), 1)
    # Door handle (small chrome dot)
    pygame.draw.rect(surf, chrome, (3, int(h * 0.35), 3, 2))
    pygame.draw.rect(surf, chrome, (w - 6, int(h * 0.35), 3, 2))

    # ── 10. Side mirrors ─────────────────────────────────────────────
    mirror_y = int(h * 0.22)
    pygame.draw.rect(surf, body_color, (0, mirror_y, 3, 5))
    pygame.draw.rect(surf, accent, (0, mirror_y, 3, 5), 1)
    pygame.draw.rect(surf, body_color, (w - 3, mirror_y, 3, 5))
    pygame.draw.rect(surf, accent, (w - 3, mirror_y, 3, 5), 1)

    # ── 11. Rear window ──────────────────────────────────────────────
    rw_top, rw_bot = int(h * 0.55), int(h * 0.68)
    rear_win = [(cx - 10, rw_top), (cx + 10, rw_top),
                (cx + 8, rw_bot), (cx - 8, rw_bot)]
    pygame.draw.polygon(surf, glass, rear_win)
    pygame.draw.lines(surf, glass_hl, True, rear_win, 1)

    # ── 12. Trunk ────────────────────────────────────────────────────
    trunk_top = int(h * 0.70)
    trunk_bot = int(h * 0.84)
    pygame.draw.rect(surf, dark, (cx - 12, trunk_top, 24, trunk_bot - trunk_top))
    pygame.draw.line(surf, chrome, (cx - 10, trunk_top), (cx + 10, trunk_top), 1)

    # ── 13. Tail lights (red + amber indicators) ─────────────────────
    tl_y = int(h * 0.84)
    # Red tail lights
    pygame.draw.rect(surf, (220, 20, 20), (4, tl_y, 8, 5), border_radius=1)
    pygame.draw.rect(surf, (220, 20, 20), (w - 12, tl_y, 8, 5), border_radius=1)
    # Amber indicators
    pygame.draw.rect(surf, (255, 160, 20), (4, tl_y + 5, 5, 3), border_radius=1)
    pygame.draw.rect(surf, (255, 160, 20), (w - 9, tl_y + 5, 5, 3), border_radius=1)

    # ── 14. Rear bumper + license plate ──────────────────────────────
    bump_y = int(h * 0.90)
    pygame.draw.rect(surf, (45, 45, 50), (5, bump_y, w - 10, h - bump_y - 2), border_radius=2)
    # License plate (white rectangle)
    plate_w = 14
    pygame.draw.rect(surf, (230, 230, 230),
                     (cx - plate_w // 2, bump_y + 1, plate_w, 4), border_radius=1)
    pygame.draw.rect(surf, (80, 80, 80),
                     (cx - plate_w // 2, bump_y + 1, plate_w, 4), 1, border_radius=1)

    # ── 15. Exhaust pipe ─────────────────────────────────────────────
    pygame.draw.circle(surf, (50, 50, 55), (cx + 8, h - 2), 2)
    pygame.draw.circle(surf, (30, 30, 35), (cx + 8, h - 2), 1)

    # ── 16. Body outline ─────────────────────────────────────────────
    pygame.draw.polygon(surf, accent, body, 1)

    return surf


# ---------------------------------------------------------------------------
# Damage overlay
# ---------------------------------------------------------------------------

def _apply_damage_overlay(base: pygame.Surface) -> pygame.Surface:
    """Return a copy of the sprite with a red-tinted damage overlay."""
    damaged = base.copy()
    overlay = pygame.Surface(base.get_size(), pygame.SRCALPHA)
    overlay.fill((200, 0, 0, 100))
    damaged.blit(overlay, (0, 0))
    w, h = base.get_size()
    pygame.draw.line(damaged, (60, 0, 0), (4, 8), (w - 6, h // 2), 2)
    pygame.draw.line(damaged, (60, 0, 0), (w - 4, 12), (6, h - 8), 2)
    return damaged


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def make_car_sprites(width: int = 40, height: int = 70) -> dict:
    """
    Return a dict of pre-rendered car sprites keyed by label:
      "ai"      — blue Lambo for AI swarm cars
      "ai_best" — bright cyan Lambo for the fittest car
      "damaged"  — red-tinted damage overlay
      "dummy"    — amber sedan for traffic NPC
    """
    return {
        "ai":       _lambo(width, height, (25, 60, 180), (40, 100, 230)),
        "ai_best":  _lambo(width, height, (0, 180, 255), (80, 230, 255)),
        "damaged":  _apply_damage_overlay(
                        _lambo(width, height, (25, 60, 180), (40, 100, 230))),
        "dummy":    _sedan(width, height, (210, 180, 50), (160, 140, 30)),
        # Extra traffic colours for variety
        "dummy_white":  _sedan(width, height, (220, 220, 225), (170, 170, 175)),
        "dummy_red":    _sedan(width, height, (180, 40, 35), (130, 25, 20)),
        "dummy_silver": _sedan(width, height, (160, 165, 175), (120, 125, 135)),
        "dummy_green":  _sedan(width, height, (40, 150, 70), (25, 110, 50)),
        "dummy_black":  _sedan(width, height, (45, 45, 50), (30, 30, 35)),
    }
