"""
streamlit_app.py - Flappy Bird AI Trainer — Streamlit Web App

Runs a full DQN training session in-browser, renders every game frame
as a PIL image (no pygame display window), and shows live training charts.
"""

import io
import os
import sys
import time
import random
from collections import deque
from typing import List, Optional, Tuple, Deque

import numpy as np
import torch
import torch.nn as nn
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

# ─── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Flappy Bird AI Trainer",
    page_icon="🐦",
    layout="wide",
)

# ════════════════════════════════════════════════════════════════════════════
#  CONFIG  (mirrors flappy_bird_ai/config.py)
# ════════════════════════════════════════════════════════════════════════════
NUM_EPISODES     = 300
MAX_STEPS        = 3000
BATCH_SIZE       = 64
LEARNING_RATE    = 0.0003
GAMMA            = 0.99
TARGET_UPDATE_FREQ = 500
EPSILON_START    = 1.0
EPSILON_MIN      = 0.01
EPSILON_DECAY    = 0.995
MEMORY_CAPACITY  = 50_000
STATE_SIZE       = 6
ACTION_SIZE      = 2
HIDDEN_SIZE      = 128
MULTI_PIPE       = True
NUM_PIPES        = 2
PIPE_SPACING     = 280
REWARD_DEATH     = -1.0
REWARD_PASS      = 1.0
REWARD_ALIVE     = 0.01
SCREEN_W         = 288
SCREEN_H         = 512
PIPE_GAP         = 160
PIPE_WIDTH       = 52
BIRD_X           = 50
BIRD_RADIUS      = 13
GROUND_H         = 90
GRAVITY          = 0.5
FLAP_STR         = -6.0
PIPE_SPEED       = 3

# ════════════════════════════════════════════════════════════════════════════
#  NEURAL NETWORK
# ════════════════════════════════════════════════════════════════════════════
class DQN(nn.Module):
    def __init__(self, state_size=STATE_SIZE, action_size=ACTION_SIZE, hidden_size=HIDDEN_SIZE):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_size),
        )

    def forward(self, x):
        return self.network(x)


# ════════════════════════════════════════════════════════════════════════════
#  REPLAY MEMORY
# ════════════════════════════════════════════════════════════════════════════
Experience = Tuple[np.ndarray, int, float, np.ndarray, float]

class ReplayMemory:
    def __init__(self, capacity: int = MEMORY_CAPACITY):
        self.memory: Deque[Experience] = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, float(done)))

    def sample(self, batch_size: int) -> List[Experience]:
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


# ════════════════════════════════════════════════════════════════════════════
#  DQN AGENT
# ════════════════════════════════════════════════════════════════════════════
class DQNAgent:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model        = DQN().to(self.device)
        self.target_model = DQN().to(self.device)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()
        self.memory    = ReplayMemory()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=LEARNING_RATE)
        self.criterion = nn.SmoothL1Loss()
        self.epsilon   = EPSILON_START
        self.train_step_count = 0

    def choose_action(self, state: np.ndarray) -> int:
        if random.random() < self.epsilon:
            return 1 if random.random() < 0.1 else 0
        t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q = self.model(t)
        return int(q.argmax().item())

    def train_step(self) -> Optional[float]:
        if len(self.memory) < BATCH_SIZE:
            return None
        batch = self.memory.sample(BATCH_SIZE)
        states, actions, rewards, next_states, dones = zip(*batch)
        states      = torch.FloatTensor(np.array(states)).to(self.device)
        actions     = torch.LongTensor(actions).to(self.device)
        rewards     = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones       = torch.FloatTensor(dones).to(self.device)
        current_q   = self.model(states).gather(1, actions.unsqueeze(1)).squeeze()
        with torch.no_grad():
            max_next_q = self.target_model(next_states).max(1)[0]
            target_q   = rewards + (1 - dones) * GAMMA * max_next_q
        loss = self.criterion(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        self.train_step_count += 1
        if self.train_step_count % TARGET_UPDATE_FREQ == 0:
            self.target_model.load_state_dict(self.model.state_dict())
        return loss.item()

    def decay_epsilon(self):
        self.epsilon = max(EPSILON_MIN, self.epsilon * EPSILON_DECAY)

    def save(self, path: str):
        torch.save(self.model.state_dict(), path)

    def load(self, path: str):
        self.model.load_state_dict(
            torch.load(path, map_location=self.device, weights_only=True)
        )
        self.target_model.load_state_dict(self.model.state_dict())


# ════════════════════════════════════════════════════════════════════════════
#  ENVIRONMENT  (headless — no pygame, renders to PIL Image)
# ════════════════════════════════════════════════════════════════════════════
class Pipe:
    def __init__(self, x: float, gap_y: int):
        self.x      = x
        self.gap_y  = gap_y
        self.passed = False


class FlappyBirdEnv:
    def __init__(self, seed=None):
        self.rng     = random.Random(seed)
        self.bird_y  = 0.0
        self.bird_vel = 0.0
        self.score   = 0
        self.pipes: List[Pipe] = []
        self._tick   = 0
        self._base_x = 0

        # Try to load sprites from flappy_bird_ai/assets
        self._sprites = self._load_sprites()

    # ── Sprite loading (graceful fallback to solid colors) ──────────────
    def _load_sprites(self):
        base = os.path.join(os.path.dirname(__file__), "flappy_bird_ai", "assets", "sprites")
        def load(name):
            try:
                return Image.open(os.path.join(base, name)).convert("RGBA")
            except Exception:
                return None

        s = {}
        s["bg"]   = load("background-day.png")
        s["base"] = load("base.png")
        s["pipe"] = load("pipe-green.png")
        s["bird"] = [
            load("bluebird-upflap.png"),
            load("bluebird-midflap.png"),
            load("bluebird-downflap.png"),
        ]
        # Pre-scale heavy assets once
        if s["bg"]:
            s["bg"] = s["bg"].resize((SCREEN_W, SCREEN_H), Image.LANCZOS)
        if s["base"]:
            s["base"] = s["base"].resize((SCREEN_W * 2, GROUND_H), Image.LANCZOS)
        if s["pipe"]:
            s["pipe"]      = s["pipe"].resize((PIPE_WIDTH, 500), Image.LANCZOS)
            s["pipe_flip"] = s["pipe"].transpose(Image.FLIP_TOP_BOTTOM)
        birds_ok = [b for b in s["bird"] if b is not None]
        if birds_ok:
            s["bird_frames"] = birds_ok
        else:
            s["bird_frames"] = []
        return s

    # ── RL interface ─────────────────────────────────────────────────────
    def reset(self) -> np.ndarray:
        self.bird_y   = SCREEN_H / 2
        self.bird_vel = 0.0
        self.score    = 0
        self._tick    = 0
        self._base_x  = 0
        pipe_count = NUM_PIPES if MULTI_PIPE else 1
        self.pipes = [
            Pipe(x=float(SCREEN_W + i * PIPE_SPACING), gap_y=self._random_gap_y())
            for i in range(pipe_count)
        ]
        return self._get_state()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        self.bird_vel += GRAVITY
        if action == 1:
            self.bird_vel = FLAP_STR
        self.bird_y  += self.bird_vel
        self._tick   += 1
        self._base_x  = (self._base_x + PIPE_SPEED) % SCREEN_W

        for p in self.pipes:
            p.x -= PIPE_SPEED
        self._respawn_offscreen()

        pipe_passed = False
        for p in self.pipes:
            if not p.passed and p.x + PIPE_WIDTH < BIRD_X:
                p.passed = True
                self.score += 1
                pipe_passed = True

        done = self._collision()
        if done:
            reward = REWARD_DEATH
        elif pipe_passed:
            reward = REWARD_PASS
        else:
            reward = REWARD_ALIVE
        if not done:
            nearest = self._nearest_pipe()
            dist = abs(self.bird_y - nearest.gap_y) / SCREEN_H
            reward += 0.3 * max(0.0, 1.0 - dist * 3)
        return self._get_state(), reward, done

    def _respawn_offscreen(self):
        for p in self.pipes:
            if p.x + PIPE_WIDTH < 0:
                max_x = max(q.x for q in self.pipes)
                p.x      = max_x + PIPE_SPACING
                p.gap_y  = self._random_gap_y()
                p.passed = False

    def _random_gap_y(self) -> int:
        lo = PIPE_GAP // 2 + 20
        hi = SCREEN_H - GROUND_H - PIPE_GAP // 2 - 20
        return self.rng.randint(lo, hi)

    def _nearest_pipe(self) -> Pipe:
        ahead = [p for p in self.pipes if p.x + PIPE_WIDTH >= BIRD_X - BIRD_RADIUS]
        return min(ahead if ahead else self.pipes, key=lambda p: p.x)

    def _collision(self) -> bool:
        if self.bird_y - BIRD_RADIUS <= 0:
            return True
        if self.bird_y + BIRD_RADIUS >= SCREEN_H - GROUND_H:
            return True
        for p in self.pipes:
            top = p.gap_y - PIPE_GAP // 2
            bot = p.gap_y + PIPE_GAP // 2
            if p.x < BIRD_X + BIRD_RADIUS and p.x + PIPE_WIDTH > BIRD_X - BIRD_RADIUS:
                if self.bird_y - BIRD_RADIUS < top:
                    return True
                if self.bird_y + BIRD_RADIUS > bot:
                    return True
        return False

    def _get_state(self) -> np.ndarray:
        p    = self._nearest_pipe()
        top  = p.gap_y - PIPE_GAP // 2
        bot  = p.gap_y + PIPE_GAP // 2
        return np.array([
            self.bird_y / SCREEN_H,
            (self.bird_vel + 10) / 20,
            (p.x - BIRD_X) / SCREEN_W,
            (self.bird_y - p.gap_y) / SCREEN_H,
            (self.bird_y - top) / SCREEN_H,
            (bot - self.bird_y) / SCREEN_H,
        ], dtype=np.float32)

    # ── PIL-based rendering ──────────────────────────────────────────────
    def render_pil(self) -> Image.Image:
        """Render the current frame as a PIL Image (no pygame needed)."""
        s   = self._sprites
        img = Image.new("RGB", (SCREEN_W, SCREEN_H))

        # 1. Background
        if s.get("bg"):
            img.paste(s["bg"].convert("RGB"), (0, 0))
        else:
            img.paste((113, 197, 207), [0, 0, SCREEN_W, SCREEN_H])

        ground_y = SCREEN_H - GROUND_H

        # 2. Pipes
        for p in self.pipes:
            px  = int(p.x)
            top = p.gap_y - PIPE_GAP // 2
            bot = p.gap_y + PIPE_GAP // 2
            if s.get("pipe_flip") and s.get("pipe"):
                top_patch = s["pipe_flip"].crop((0, 500 - top, PIPE_WIDTH, 500))
                img.paste(top_patch, (px, 0), mask=top_patch.split()[3])
                img.paste(s["pipe"],  (px, bot), mask=s["pipe"].split()[3])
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
                fill=(255, 220, 50)
            )

        # 5. Score
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("arial.ttf", 36)
        except Exception:
            font = ImageFont.load_default()
        txt = str(self.score)
        bbox = draw.textbbox((0, 0), txt, font=font)
        tw   = bbox[2] - bbox[0]
        cx   = SCREEN_W // 2 - tw // 2
        draw.text((cx + 2, 22), txt, fill=(0, 0, 0), font=font)
        draw.text((cx,     20), txt, fill=(255, 255, 255), font=font)

        return img


# ════════════════════════════════════════════════════════════════════════════
#  STREAMLIT  UI
# ════════════════════════════════════════════════════════════════════════════
MODEL_PATH = os.path.join(os.path.dirname(__file__), "flappy_bird_ai", "model.pth")


def model_exists() -> bool:
    return os.path.exists(MODEL_PATH)


# ── Persistent session state ─────────────────────────────────────────────
if "scores"           not in st.session_state: st.session_state.scores       = []
if "best_score"       not in st.session_state: st.session_state.best_score   = 0
if "training_done"    not in st.session_state: st.session_state.training_done = False
if "agent"            not in st.session_state: st.session_state.agent        = None
if "watch_running"    not in st.session_state: st.session_state.watch_running = False


# ── Title ────────────────────────────────────────────────────────────────
st.title("🐦 Flappy Bird — AI Trainer")
st.caption("Deep Q-Learning agent trained entirely in the browser via Streamlit")

tab_train, tab_watch, tab_about = st.tabs(["🏋️ Train", "👁️ Watch AI Play", "ℹ️ About"])


# ════════════════════════════════════════════════════════════════════════════
#  TAB 1 — TRAIN
# ════════════════════════════════════════════════════════════════════════════
with tab_train:
    col_ctrl, col_chart = st.columns([1, 2])

    with col_ctrl:
        st.subheader("⚙️ Training Settings")
        episodes  = st.slider("Episodes", 50, 1000, NUM_EPISODES, step=50)
        eps_decay = st.slider("Epsilon Decay", 0.990, 0.999, EPSILON_DECAY, step=0.001, format="%.3f")
        render_every = st.slider("Render game preview every N episodes", 10, 100, 25, step=5)
        resume    = st.checkbox("Resume from saved model", value=False)

        st.divider()
        start_btn = st.button("🚀 Start Training", type="primary", use_container_width=True)
        stop_flag = st.empty()   # will hold "Stop" button once training starts

    with col_chart:
        st.subheader("📈 Live Training Progress")
        chart_placeholder   = st.empty()
        metrics_placeholder = st.empty()
        preview_placeholder = st.empty()

    if start_btn:
        # ── Setup ──────────────────────────────────────────────────────
        agent = DQNAgent()
        agent.epsilon = EPSILON_START

        if resume and model_exists():
            try:
                agent.load(MODEL_PATH)
                agent.epsilon = EPSILON_MIN
                st.success("Resumed from saved model.")
            except Exception as e:
                st.warning(f"Could not load model: {e}. Starting fresh.")

        env    = FlappyBirdEnv()
        scores: List[int] = []
        best   = 0
        st.session_state.training_done = False

        progress_bar = st.progress(0, text="Starting…")

        # ── Episode loop ───────────────────────────────────────────────
        for ep in range(episodes):
            state = env.reset()
            done  = False
            step  = 0
            render_this = (ep % render_every == 0)

            while not done and step < MAX_STEPS:
                action = agent.choose_action(state)
                next_state, reward, done = env.step(action)
                agent.memory.push(state, action, reward, next_state, done)
                agent.train_step()
                state = next_state
                step += 1

                # Show a preview frame mid-episode
                if render_this and step % 10 == 0:
                    frame = env.render_pil()
                    buf   = io.BytesIO()
                    frame.save(buf, format="PNG")
                    preview_placeholder.image(
                        buf.getvalue(),
                        caption=f"Episode {ep} | Step {step}",
                        width=SCREEN_W,
                    )

            agent.decay_epsilon()
            scores.append(env.score)
            if env.score > best:
                best = env.score
                agent.save(MODEL_PATH)

            # Update live chart every 5 episodes
            if ep % 5 == 0 or ep == episodes - 1:
                import plotly.graph_objects as go
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    y=scores, mode="lines",
                    line=dict(color="#4287f5", width=1.5),
                    name="Score",
                ))
                window = 20
                if len(scores) >= window:
                    roll = np.convolve(scores, np.ones(window)/window, mode="valid")
                    fig.add_trace(go.Scatter(
                        x=list(range(window-1, len(scores))),
                        y=roll, mode="lines",
                        line=dict(color="#f54242", width=2),
                        name=f"Avg {window}",
                    ))
                fig.update_layout(
                    xaxis_title="Episode",
                    yaxis_title="Pipes Passed",
                    height=320,
                    margin=dict(l=40, r=10, t=10, b=40),
                    legend=dict(orientation="h"),
                )
                chart_placeholder.plotly_chart(fig, use_container_width=True)

                last_100 = scores[-100:] if len(scores) >= 100 else scores
                metrics_placeholder.markdown(
                    f"**Episode:** {ep+1}/{episodes} &nbsp;|&nbsp; "
                    f"**Score:** {env.score} &nbsp;|&nbsp; "
                    f"**Best:** {best} &nbsp;|&nbsp; "
                    f"**Avg(last 100):** {np.mean(last_100):.1f} &nbsp;|&nbsp; "
                    f"**ε:** {agent.epsilon:.3f}"
                )

            progress_bar.progress((ep + 1) / episodes, text=f"Episode {ep+1}/{episodes}")

        # ── Done ───────────────────────────────────────────────────────
        progress_bar.empty()
        st.success(f"✅ Training complete! Best score: **{best}** | Model saved.")
        st.session_state.scores       = scores
        st.session_state.best_score   = best
        st.session_state.training_done = True
        st.session_state.agent        = agent


# ════════════════════════════════════════════════════════════════════════════
#  TAB 2 — WATCH AI PLAY
# ════════════════════════════════════════════════════════════════════════════
with tab_watch:
    st.subheader("👁️ Watch the Trained AI Play")

    if not model_exists():
        st.warning("No trained model found. Train the agent first (Train tab).")
    else:
        col_a, col_b = st.columns([1, 2])
        with col_a:
            games      = st.slider("Number of games to watch", 1, 20, 5)
            speed_mult = st.select_slider("Playback speed", options=["Slow", "Normal", "Fast"], value="Normal")
            delay_map  = {"Slow": 0.05, "Normal": 0.02, "Fast": 0.005}
            frame_delay = delay_map[speed_mult]
            watch_btn  = st.button("▶️ Watch AI Play", type="primary", use_container_width=True)

        with col_b:
            frame_slot  = st.empty()
            info_slot   = st.empty()

        if watch_btn:
            agent = DQNAgent()
            try:
                agent.load(MODEL_PATH)
            except Exception as e:
                st.error(f"Failed to load model: {e}")
                st.stop()

            agent.epsilon = 0.0
            agent.model.eval()
            env = FlappyBirdEnv()

            game_scores = []
            for g in range(games):
                state = env.reset()
                done  = False
                while not done:
                    action = agent.choose_action(state)
                    state, _, done = env.step(action)
                    frame = env.render_pil()
                    buf   = io.BytesIO()
                    frame.save(buf, format="PNG")
                    frame_slot.image(buf.getvalue(), caption=f"Game {g+1} | Score: {env.score}", width=SCREEN_W)
                    info_slot.markdown(f"**Game {g+1}/{games}** — pipes passed: **{env.score}**")
                    time.sleep(frame_delay)

                game_scores.append(env.score)
                time.sleep(0.3)

            st.success(f"Finished {games} games. Scores: {game_scores} | Best: {max(game_scores)}")


# ════════════════════════════════════════════════════════════════════════════
#  TAB 3 — ABOUT
# ════════════════════════════════════════════════════════════════════════════
with tab_about:
    st.subheader("About This App")
    st.markdown("""
This app trains a **Deep Q-Network (DQN)** agent to play **Flappy Bird** entirely in your browser.

### How DQN Works
| Component | Role |
|---|---|
| **Q-Network** | Maps game state → expected reward for each action |
| **Replay Memory** | Stores past experiences; random sampling breaks correlation |
| **Target Network** | Frozen copy of Q-Network; updated every N steps for stability |
| **ε-greedy Policy** | Starts exploring randomly, shifts to exploiting learned values |
| **Bellman Equation** | `Q(s,a) = r + γ · max Q(s', a')` — the core learning signal |

### State Vector (6 features)
```
[ bird_y/H,  bird_vel,  pipe_x_dist,  bird_to_gap,  bird_to_top,  bird_to_bot ]
```

### Tech Stack
- **PyTorch** — neural network & training
- **Streamlit** — web UI & live visualizations
- **Plotly** — interactive training charts
- **PIL / Pillow** — headless frame rendering (no pygame needed)

### Model
The trained model is saved as `flappy_bird_ai/model.pth` and loaded for inference on the **Watch** tab.
""")

    if st.session_state.scores:
        st.subheader("📊 Last Training Run")
        import plotly.graph_objects as go
        s = st.session_state.scores
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=s, mode="lines", name="Score", line=dict(color="#4287f5")))
        window = 50
        if len(s) >= window:
            roll = np.convolve(s, np.ones(window)/window, mode="valid")
            fig.add_trace(go.Scatter(
                x=list(range(window-1, len(s))), y=roll,
                mode="lines", name="Avg 50", line=dict(color="#f54242", width=2),
            ))
        fig.update_layout(xaxis_title="Episode", yaxis_title="Pipes Passed", height=350)
        st.plotly_chart(fig, use_container_width=True)
        st.metric("Best Score", st.session_state.best_score)
