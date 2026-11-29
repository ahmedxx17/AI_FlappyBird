"""game_engine.py - Headless Flappy Bird environment for browser/cloud deployment.

Matches the physics, state representation, reward shaping, and sprite assets
of flappy_bird_ai/environment.py without requiring desktop Pygame display windows.
"""

import os
import random
from typing import List, Optional, Tuple, TypedDict

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Re-use exact configuration constants
SCREEN_W    = 400
SCREEN_H    = 600
GRAVITY     = 0.5
FLAP_STR    = -6.0
PIPE_SPEED  = 3
PIPE_GAP    = 180
PIPE_WIDTH  = 60
BIRD_X      = 50
BIRD_RADIUS = 15
GAP_MARGIN  = 20
GROUND_H    = 100
PIPE_SPACING = 280
NUM_PIPES   = 2

# Rewards
REWARD_DEATH = -1.0
REWARD_PASS  = 1.0
REWARD_ALIVE = 0.01


class PipeDict(TypedDict):
    x: float
    gap_y: int
    passed: bool


class HeadlessFlappyBirdEnv:
    """A headless Flappy Bird environment matching flappy_bird_ai dynamics."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = random.Random(seed) if seed is not None else random.Random()
        self.bird_y   = 0.0
        self.bird_vel = 0.0
        self.score    = 0
        self.pipes: List[PipeDict] = []
        self._tick    = 0
        self._base_x  = 0
        self._sprites = self._load_sprites()

    def _load_sprites(self):
        sprites_dir = os.path.join(os.path.dirname(__file__), "flappy_bird_ai", "assets", "sprites")

        def load_img(filename: str):
            path = os.path.join(sprites_dir, filename)
            try:
                if os.path.exists(path):
                    return Image.open(path).convert("RGBA")
            except Exception:
                pass
            return None

        s = {}
        s["bg"]   = load_img("background-day.png")
        s["base"] = load_img("base.png")
        s["pipe"] = load_img("pipe-green.png")
        s["bird"] = [
            load_img("bluebird-upflap.png"),
            load_img("bluebird-midflap.png"),
            load_img("bluebird-downflap.png"),
        ]

        if s["bg"]:
            s["bg"] = s["bg"].resize((SCREEN_W, SCREEN_H), Image.LANCZOS)
        if s["base"]:
            s["base"] = s["base"].resize((SCREEN_W * 2, GROUND_H), Image.LANCZOS)
        if s["pipe"]:
            s["pipe"]      = s["pipe"].resize((PIPE_WIDTH, 500), Image.LANCZOS)
            s["pipe_flip"] = s["pipe"].transpose(Image.FLIP_TOP_BOTTOM)

        valid_birds = [b for b in s["bird"] if b is not None]
        s["bird_frames"] = valid_birds if valid_birds else []
        return s

    def reset(self) -> np.ndarray:
        """Reset environment to initial state."""
        self.bird_y   = float(SCREEN_H / 2)
        self.bird_vel = 0.0
        self.score    = 0
        self._tick    = 0
        self._base_x  = 0

        self.pipes = []
        for i in range(NUM_PIPES):
            self.pipes.append({
                "x": float(SCREEN_W + i * PIPE_SPACING),
                "gap_y": self._random_gap_y(),
                "passed": False,
            })
        return self._get_state()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        """Advance game by 1 tick (action: 0=glide, 1=flap)."""
        self.bird_vel += GRAVITY
        if action == 1:
            self.bird_vel = FLAP_STR
        self.bird_y += self.bird_vel
        self._tick  += 1
        self._base_x = (self._base_x + PIPE_SPEED) % SCREEN_W

        for pipe in self.pipes:
            pipe["x"] -= PIPE_SPEED

        self._respawn_offscreen_pipes()

        pipe_passed = False
        for pipe in self.pipes:
            if not pipe["passed"] and pipe["x"] + PIPE_WIDTH < BIRD_X:
                pipe["passed"] = True
                self.score    += 1
                pipe_passed    = True

        done = self._check_collision()

        if done:
            reward = REWARD_DEATH
        elif pipe_passed:
            reward = REWARD_PASS
        else:
            reward = REWARD_ALIVE

        # Proximity bonus toward gap center
        if not done:
            nearest = self._nearest_pipe()
            dist_to_gap     = abs(self.bird_y - nearest["gap_y"]) / SCREEN_H
            proximity_bonus = 0.3 * max(0.0, 1.0 - dist_to_gap * 3)
            reward += proximity_bonus

        return self._get_state(), reward, done

    def _respawn_offscreen_pipes(self) -> None:
        for pipe in self.pipes:
            if pipe["x"] + PIPE_WIDTH < 0:
                max_x          = max(p["x"] for p in self.pipes)
                pipe["x"]      = max_x + PIPE_SPACING
                pipe["gap_y"]  = self._random_gap_y()
                pipe["passed"] = False

    def _random_gap_y(self) -> int:
        return self.rng.randint(
            PIPE_GAP // 2 + GAP_MARGIN,
            SCREEN_H - GROUND_H - PIPE_GAP // 2 - GAP_MARGIN,
        )

    def _nearest_pipe(self) -> PipeDict:
        ahead = [p for p in self.pipes if p["x"] + PIPE_WIDTH >= BIRD_X - BIRD_RADIUS]
        if ahead:
            return min(ahead, key=lambda p: p["x"])
        return min(self.pipes, key=lambda p: p["x"])

    def _check_collision(self) -> bool:
        # Ceiling & Ground
        if self.bird_y - BIRD_RADIUS <= 0:
            return True
        if self.bird_y + BIRD_RADIUS >= SCREEN_H - GROUND_H:
            return True

        # Pipes
        for pipe in self.pipes:
            px       = pipe["x"]
            gap_y    = pipe["gap_y"]
            pipe_top = gap_y - PIPE_GAP // 2
            pipe_bot = gap_y + PIPE_GAP // 2
            if px < BIRD_X + BIRD_RADIUS and px + PIPE_WIDTH > BIRD_X - BIRD_RADIUS:
                if self.bird_y - BIRD_RADIUS < pipe_top:
                    return True
                if self.bird_y + BIRD_RADIUS > pipe_bot:
                    return True
        return False

    def _get_state(self) -> np.ndarray:
        """Returns 6-element normalized state vector matching original model."""
        pipe     = self._nearest_pipe()
        pipe_x   = pipe["x"]
        gap_y    = pipe["gap_y"]
        pipe_top = gap_y - PIPE_GAP // 2
        pipe_bot = gap_y + PIPE_GAP // 2

        return np.array(
            [
                self.bird_y / SCREEN_H,
                (self.bird_vel + 10) / 20,
                (pipe_x - BIRD_X) / SCREEN_W,
                (self.bird_y - gap_y) / SCREEN_H,
                (self.bird_y - pipe_top) / SCREEN_H,
                (pipe_bot - self.bird_y) / SCREEN_H,
            ],
            dtype=np.float32,
        )

    def get_telemetry(self) -> dict:
        """Detailed info for live telemetry dashboard."""
        pipe = self._nearest_pipe()
        return {
            "bird_y": round(float(self.bird_y), 1),
            "bird_vel": round(float(self.bird_vel), 2),
            "pipe_dist": round(float(pipe["x"] - BIRD_X), 1),
            "gap_y": int(pipe["gap_y"]),
            "vertical_diff": round(float(self.bird_y - pipe["gap_y"]), 1),
            "score": self.score,
            "tick": self._tick,
        }

    def render_pil(self) -> Image.Image:
        """Render high-fidelity game frame as PIL Image."""
        s   = self._sprites
        img = Image.new("RGB", (SCREEN_W, SCREEN_H))

        # 1. Background
        if s.get("bg"):
            img.paste(s["bg"].convert("RGB"), (0, 0))
        else:
            img.paste((113, 197, 207), [0, 0, SCREEN_W, SCREEN_H])

        ground_y = SCREEN_H - GROUND_H

        # 2. Pipes
        for pipe in self.pipes:
            px  = int(pipe["x"])
            top = pipe["gap_y"] - PIPE_GAP // 2
            bot = pipe["gap_y"] + PIPE_GAP // 2

            if s.get("pipe_flip") and s.get("pipe"):
                top_h = max(1, min(500, top))
                top_patch = s["pipe_flip"].crop((0, 500 - top_h, PIPE_WIDTH, 500))
                img.paste(top_patch, (px, top - top_h), mask=top_patch.split()[3])
                img.paste(s["pipe"], (px, bot), mask=s["pipe"].split()[3])
            else:
                draw = ImageDraw.Draw(img)
                draw.rectangle([px, 0, px + PIPE_WIDTH, top], fill=(115, 181, 54))
                draw.rectangle([px, bot, px + PIPE_WIDTH, SCREEN_H], fill=(115, 181, 54))

        # 3. Ground
        if s.get("base"):
            img.paste(s["base"].convert("RGB"), (-int(self._base_x), ground_y))
        else:
            draw = ImageDraw.Draw(img)
            draw.rectangle([0, ground_y, SCREEN_W, SCREEN_H], fill=(222, 216, 149))

        # 4. Bird
        frame_idx = (self._tick // 5) % 3
        frames    = s.get("bird_frames", [])
        bx, by    = BIRD_X, int(self.bird_y)

        if frames:
            bird_surf = frames[min(frame_idx, len(frames) - 1)].copy()
            tilt      = max(-30, min(35, int(-self.bird_vel * 3)))
            bird_surf = bird_surf.rotate(-tilt, expand=True, resample=Image.BICUBIC)
            bw, bh    = bird_surf.size
            paste_x   = bx - bw // 2
            paste_y   = by - bh // 2
            img.paste(bird_surf, (paste_x, paste_y), mask=bird_surf.split()[3])
        else:
            draw = ImageDraw.Draw(img)
            draw.ellipse(
                [bx - BIRD_RADIUS, by - BIRD_RADIUS, bx + BIRD_RADIUS, by + BIRD_RADIUS],
                fill=(255, 220, 50),
            )

        # 5. Score overlay (centered with drop shadow)
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("arial.ttf", 40)
        except Exception:
            font = ImageFont.load_default()

        txt  = str(self.score)
        bbox = draw.textbbox((0, 0), txt, font=font)
        tw   = bbox[2] - bbox[0]
        cx   = SCREEN_W // 2 - tw // 2
        draw.text((cx + 2, 22), txt, fill=(0, 0, 0), font=font)
        draw.text((cx, 20), txt, fill=(255, 255, 255), font=font)

        return img
