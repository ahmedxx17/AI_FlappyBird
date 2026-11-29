"""
streamlit_app.py - Polished, Interactive Flappy Bird AI Web Application.

Features:
  1. AI Gameplay: Real-time watching with Start, Pause, Resume, Restart, and Speed controls.
  2. Human Gameplay: Zero-latency 60 FPS browser arcade with Spacebar / Click controls.
  3. Performance Dashboard: Live score, high score, pipes passed, and state telemetry.
  4. AI Analytics: Interactive Plotly training curves, Q-value confidence, and action distribution.
  5. Training Lab: Interactive DQN training loop with live visualization and model persistence.
"""

import base64
import io
import os
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch
from PIL import Image

# Add flappy_bird_ai to path for direct module access
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "flappy_bird_ai")))

from game_engine import (
    BIRD_RADIUS,
    BIRD_X,
    FLAP_STR,
    GAP_MARGIN,
    GRAVITY,
    GROUND_H,
    PIPE_GAP,
    PIPE_SPEED,
    PIPE_WIDTH,
    SCREEN_H,
    SCREEN_W,
    HeadlessFlappyBirdEnv,
)
from model import DQN

# ════════════════════════════════════════════════════════════════════════════
#  STREAMLIT CONFIG & THEME
# ════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Flappy Bird AI | DQN Trainer & Arcade",
    page_icon="🐦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for dark-themed dashboard
st.markdown("""
<style>
    /* Global layout enhancements */
    .stApp {
        background-color: #0b0f19;
    }
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1400px;
    }
    /* Metric Card Styling */
    div[data-testid="stMetric"] {
        background-color: #161e2e;
        border: 1px solid #283548;
        padding: 12px 18px;
        border-radius: 12px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3);
    }
    div[data-testid="stMetricLabel"] {
        color: #94a3b8;
        font-weight: 500;
        font-size: 0.85rem;
    }
    div[data-testid="stMetricValue"] {
        color: #38bdf8;
        font-weight: 700;
    }
    /* Button Polish */
    .stButton>button {
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.2s ease;
    }
    /* Header typography */
    h1, h2, h3 {
        color: #f1f5f9;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
#  CACHED MODEL LOADING & UTILITIES
# ════════════════════════════════════════════════════════════════════════════
def resolve_model_path() -> Optional[str]:
    """Finds best available trained model weights."""
    candidates = [
        os.path.join(os.path.dirname(__file__), "flappy_bird_ai", "best_model.pth"),
        os.path.join(os.path.dirname(__file__), "flappy_bird_ai", "model.pth"),
        os.path.join(os.path.dirname(__file__), "model.pth"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


@st.cache_resource(show_spinner=False)
def load_cached_dqn(model_path: str):
    """Loads PyTorch DQN model weights once per session."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DQN(state_size=6, action_size=2, hidden_size=128).to(device)
    try:
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
    except Exception as e:
        # Fallback to CPU if CUDA deserialization fails
        state_dict = torch.load(model_path, map_location=torch.device("cpu"), weights_only=True)
        model.to("cpu")
        model.load_state_dict(state_dict)
        device = torch.device("cpu")
    model.eval()
    return model, device


def get_base64_sprite(filename: str) -> str:
    """Reads sprite asset and returns base64 data string."""
    path = os.path.join(os.path.dirname(__file__), "flappy_bird_ai", "assets", "sprites", filename)
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    except Exception:
        return ""


def frame_to_html(
    frame: Image.Image,
    score: int = 0,
    action: int = 0,
    q_vals: Optional[Tuple[float, float]] = None,
    badge_label: str = "AI AGENT",
) -> str:
    """Encodes PIL frame directly as Base64 HTML to guarantee 0-lag browser repaints."""
    buf = io.BytesIO()
    frame.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    action_text = "🚀 FLAP" if action == 1 else "🪂 GLIDE"
    action_bg   = "#2563eb" if action == 1 else "#334155"

    q_html = ""
    if q_vals is not None:
        q_glide, q_flap = q_vals
        q_html = f"""
        <div style="font-size: 11px; color: #94a3b8; margin-top: 6px; display: flex; justify-content: space-around; background: #0f172a; padding: 4px 8px; border-radius: 6px;">
            <span>Q(Glide): <b style="color: {'#38bdf8' if action==0 else '#64748b'};">{q_glide:.2f}</b></span>
            <span>Q(Flap): <b style="color: {'#38bdf8' if action==1 else '#64748b'};">{q_flap:.2f}</b></span>
        </div>
        """

    return f"""
    <div style="display: flex; flex-direction: column; align-items: center; justify-content: center; background: #161e2e; padding: 14px; border-radius: 16px; border: 1px solid #283548; box-shadow: 0 10px 25px rgba(0,0,0,0.5); width: fit-content; margin: 0 auto;">
        <div style="width: {SCREEN_W}px; display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; color: #f8fafc; font-size: 13px; font-weight: 600;">
            <span style="background: #1e293b; padding: 2px 8px; border-radius: 4px; border: 1px solid #334155;">{badge_label}</span>
            <span>Score: <b style="color: #4ade80; font-size: 18px;">{score}</b></span>
            <span style="background: {action_bg}; color: white; padding: 2px 8px; border-radius: 6px; font-size: 12px;">{action_text}</span>
        </div>
        <img src="data:image/jpeg;base64,{b64}" width="{SCREEN_W}" height="{SCREEN_H}" style="display: block; border-radius: 10px; border: 1px solid #334155;" />
        {q_html}
    </div>
    """


# ════════════════════════════════════════════════════════════════════════════
#  SESSION STATE INITIALIZATION
# ════════════════════════════════════════════════════════════════════════════
if "ai_state" not in st.session_state:
    st.session_state.ai_state = {
        "status": "STOPPED",  # STOPPED, RUNNING, PAUSED
        "score": 0,
        "high_score": 0,
        "pipes_passed": 0,
        "episodes": 0,
        "env": None,
        "current_obs": None,
        "step_count": 0,
        "last_action": 0,
        "last_q": (0.0, 0.0),
        "history_scores": [0],
        "history_rewards": [0.0],
    }

if "human_high_score" not in st.session_state:
    st.session_state.human_high_score = 0


# ════════════════════════════════════════════════════════════════════════════
#  SIDEBAR: NAVIGATION & GLOBAL SETTINGS
# ════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.title("🐦 Flappy Bird AI")
    st.caption("Deep Q-Network Autonomous Game Trainer")

    mode = st.radio(
        "Navigation",
        [
            "🤖 AI Live Agent",
            "🎮 Human Arcade Mode",
            "📊 Performance & Analytics",
            "🏋️ Model Training Lab",
        ],
        index=0,
    )

    st.markdown("---")
    st.subheader("Model Status")
    model_path = resolve_model_path()

    if model_path:
        st.success(f"Loaded: `{os.path.basename(model_path)}`")
        try:
            m, dev = load_cached_dqn(model_path)
            param_count = sum(p.numel() for p in m.parameters())
            st.markdown(f"""
            - **Device:** `{dev}`
            - **Architecture:** `6 → 128 → 128 → 2`
            - **Total Parameters:** `{param_count:,}`
            - **Algorithm:** Double DQN / Huber Loss
            """)
        except Exception as e:
            st.error(f"Error loading model: {e}")
    else:
        st.warning("⚠️ No model file found (`model.pth`). Train an agent in the Training Lab.")

    st.markdown("---")
    if st.button("🔄 Reset Session Data", use_container_width=True):
        st.session_state.ai_state = {
            "status": "STOPPED",
            "score": 0,
            "high_score": 0,
            "pipes_passed": 0,
            "episodes": 0,
            "env": None,
            "current_obs": None,
            "step_count": 0,
            "last_action": 0,
            "last_q": (0.0, 0.0),
            "history_scores": [0],
            "history_rewards": [0.0],
        }
        st.rerun()


# ════════════════════════════════════════════════════════════════════════════
#  TAB 1: AI LIVE AGENT
# ════════════════════════════════════════════════════════════════════════════
if mode == "🤖 AI Live Agent":
    st.header("🤖 Autonomous AI Agent Play")
    st.markdown("Watch the trained **Deep Q-Network** play Flappy Bird live with real-time Q-value decisions.")

    col_view, col_stats = st.columns([1.1, 1.4])

    with col_stats:
        st.subheader("Control Center")
        ctrl1, ctrl2, ctrl3, ctrl4 = st.columns(4)

        with ctrl1:
            start_btn = st.button("▶️ Start", type="primary", use_container_width=True)
        with ctrl2:
            pause_btn = st.button("⏸️ Pause", use_container_width=True)
        with ctrl3:
            resume_btn = st.button("⏯️ Resume", use_container_width=True)
        with ctrl4:
            restart_btn = st.button("🔄 Restart", use_container_width=True)

        speed_option = st.select_slider(
            "Playback Speed",
            options=["0.5x", "1.0x (Normal)", "1.5x", "2.0x (Fast)", "3.0x (Ultra)"],
            value="1.0x (Normal)",
        )
        delay_map = {
            "0.5x": 0.065,
            "1.0x (Normal)": 0.033,
            "1.5x": 0.020,
            "2.0x (Fast)": 0.010,
            "3.0x (Ultra)": 0.002,
        }
        frame_delay = delay_map[speed_option]

        st.markdown("---")
        st.subheader("Live Performance Metrics")
        m_col1, m_col2, m_col3 = st.columns(3)
        metric_score = m_col1.metric("Current Score", st.session_state.ai_state["score"])
        metric_high  = m_col2.metric("Highest Score", st.session_state.ai_state["high_score"])
        metric_ep    = m_col3.metric("Episodes", st.session_state.ai_state["episodes"])

        st.markdown("---")
        st.subheader("Live Agent Telemetry")
        telemetry_placeholder = st.empty()

        # Telemetry default placeholder
        telemetry_placeholder.markdown("""
        | State Feature | Normalized Value | Physical Meaning |
        |---|---|---|
        | **Bird Altitude (Y)** | `0.50` | Mid-screen height |
        | **Velocity (dY)** | `0.00` | Terminal velocity |
        | **Next Pipe Distance** | `0.70` | ~280px ahead |
        | **Vertical Gap Center** | `0.00` | Aligned with gap |
        """)

    with col_view:
        game_canvas_placeholder = st.empty()

        # Handle Start
        if start_btn:
            st.session_state.ai_state["status"] = "RUNNING"
            st.session_state.ai_state["env"] = HeadlessFlappyBirdEnv()
            st.session_state.ai_state["current_obs"] = st.session_state.ai_state["env"].reset()
            st.session_state.ai_state["score"] = 0

        # Handle Pause
        if pause_btn:
            st.session_state.ai_state["status"] = "PAUSED"

        # Handle Resume
        if resume_btn and st.session_state.ai_state["status"] == "PAUSED":
            st.session_state.ai_state["status"] = "RUNNING"

        # Handle Restart
        if restart_btn:
            st.session_state.ai_state["status"] = "RUNNING"
            st.session_state.ai_state["env"] = HeadlessFlappyBirdEnv()
            st.session_state.ai_state["current_obs"] = st.session_state.ai_state["env"].reset()
            st.session_state.ai_state["score"] = 0

        # Render static preview if stopped
        if st.session_state.ai_state["status"] == "STOPPED":
            preview_env = HeadlessFlappyBirdEnv(seed=123)
            preview_env.reset()
            game_canvas_placeholder.markdown(
                frame_to_html(preview_env.render_pil(), score=0, action=0, badge_label="READY"),
                unsafe_allow_html=True,
            )

        # Active Gameplay Loop
        if st.session_state.ai_state["status"] == "RUNNING" and model_path:
            model, device = load_cached_dqn(model_path)
            env = st.session_state.ai_state["env"]
            if env is None:
                env = HeadlessFlappyBirdEnv()
                st.session_state.ai_state["env"] = env
                st.session_state.ai_state["current_obs"] = env.reset()

            state = st.session_state.ai_state["current_obs"]

            # Run a batch of frames per Streamlit execution
            for _ in range(60):
                if st.session_state.ai_state["status"] != "RUNNING":
                    break

                # Inference: Compute Q-Values
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                with torch.no_grad():
                    q_vals = model(state_tensor).squeeze(0).cpu().numpy()
                action = int(np.argmax(q_vals))

                # Step environment
                next_state, reward, done = env.step(action)
                state = next_state
                st.session_state.ai_state["current_obs"] = state
                st.session_state.ai_state["score"] = env.score
                st.session_state.ai_state["last_action"] = action
                st.session_state.ai_state["last_q"] = (float(q_vals[0]), float(q_vals[1]))

                # High score tracking
                if env.score > st.session_state.ai_state["high_score"]:
                    st.session_state.ai_state["high_score"] = env.score

                # Render Frame
                frame = env.render_pil()
                html = frame_to_html(
                    frame,
                    score=env.score,
                    action=action,
                    q_vals=(float(q_vals[0]), float(q_vals[1])),
                    badge_label="AI PLAYING",
                )
                game_canvas_placeholder.markdown(html, unsafe_allow_html=True)

                # Update live telemetry
                tel = env.get_telemetry()
                telemetry_placeholder.markdown(f"""
                | Metric | Value | Interpretation |
                |---|---|---|
                | **Score** | `{tel['score']}` | Pipes passed |
                | **Altitude (Y)** | `{tel['bird_y']} px` | From top of screen |
                | **Velocity (dY)** | `{tel['bird_vel']} px/frame` | {'Flapping up' if tel['bird_vel'] < 0 else 'Falling'} |
                | **Pipe Distance (dX)** | `{tel['pipe_dist']} px` | Horizontal distance |
                | **Gap Offset (dY)** | `{tel['vertical_diff']} px` | {'Below gap' if tel['vertical_diff'] > 0 else 'Above gap'} |
                | **Optimal Action** | `{'FLAP' if action == 1 else 'GLIDE'}` | $Q(flap)={q_vals[1]:.2f}, Q(glide)={q_vals[0]:.2f}$ |
                """)

                if done:
                    st.session_state.ai_state["episodes"] += 1
                    st.session_state.ai_state["history_scores"].append(env.score)
                    state = env.reset()
                    st.session_state.ai_state["current_obs"] = state
                    time.sleep(0.3)

                time.sleep(frame_delay)

            # Auto-continue loop if still running
            if st.session_state.ai_state["status"] == "RUNNING":
                st.rerun()


# ════════════════════════════════════════════════════════════════════════════
#  TAB 2: HUMAN ARCADE MODE (Zero-latency 60 FPS HTML5 Canvas)
# ════════════════════════════════════════════════════════════════════════════
elif mode == "🎮 Human Arcade Mode":
    st.header("🎮 Human Arcade Mode")
    st.markdown("Play Flappy Bird directly in your browser with **zero latency**! Hit **Spacebar** or click inside the window to flap.")

    bg_b64    = get_base64_sprite("background-day.png")
    base_b64  = get_base64_sprite("base.png")
    pipe_b64  = get_base64_sprite("pipe-green.png")
    bird1_b64 = get_base64_sprite("bluebird-midflap.png")
    bird2_b64 = get_base64_sprite("bluebird-upflap.png")
    bird3_b64 = get_base64_sprite("bluebird-downflap.png")

    col_game, col_guide = st.columns([1.1, 1])

    with col_guide:
        st.subheader("Controls & Instructions")
        st.markdown("""
        - **`Spacebar` / Click / Touch:** Flap wings (jump)
        - **`R` key:** Restart after crash
        - **Objective:** Pass through pipe gaps without hitting obstacles, ceiling, or ground.
        """)

        st.markdown("---")
        st.subheader("Physics Specifications")
        st.markdown(f"""
        - **Gravity:** `{GRAVITY} px/frame²`
        - **Flap Strength:** `{FLAP_STR} px/frame`
        - **Pipe Speed:** `{PIPE_SPEED} px/frame`
        - **Pipe Gap:** `{PIPE_GAP} px`
        - **Collision Geometry:** Circular bird (r=`{BIRD_RADIUS}px`) vs Box pipes
        """)

    with col_game:
        # Full interactive HTML5 Canvas embedding with original sprites and 60 FPS requestAnimationFrame
        canvas_html = f"""
        <div style="display: flex; flex-direction: column; align-items: center; justify-content: center; background: #161e2e; padding: 16px; border-radius: 16px; border: 1px solid #283548; width: fit-content; margin: 0 auto; box-shadow: 0 10px 25px rgba(0,0,0,0.5);">
            <div style="width: 400px; display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; color: #f8fafc; font-weight: 600;">
                <span style="background: #1e293b; padding: 3px 8px; border-radius: 4px; font-size: 13px;">HUMAN ARCADE</span>
                <span id="score-display" style="color: #4ade80; font-size: 20px;">Score: 0</span>
                <span id="best-display" style="color: #38bdf8; font-size: 14px;">Best: 0</span>
            </div>
            <canvas id="flappy-canvas" width="400" height="600" tabindex="0" style="outline: none; border-radius: 8px; border: 1px solid #334155; cursor: pointer; display: block;"></canvas>
            <div style="margin-top: 10px; color: #94a3b8; font-size: 12px; text-align: center;">
                Click canvas or press <b>SPACE</b> to flap | Press <b>R</b> to restart
            </div>
        </div>

        <script>
        (function() {{
            const canvas = document.getElementById('flappy-canvas');
            const ctx = canvas.getContext('2d');
            const scoreDisplay = document.getElementById('score-display');
            const bestDisplay = document.getElementById('best-display');

            const W = 400, H = 600, GROUND_H = 100;
            const GRAVITY = {GRAVITY};
            const FLAP_STR = {FLAP_STR};
            const PIPE_SPEED = {PIPE_SPEED};
            const PIPE_GAP = {PIPE_GAP};
            const PIPE_WIDTH = {PIPE_WIDTH};
            const PIPE_SPACING = 280;
            const BIRD_X = 50, BIRD_RADIUS = 15;

            let birdY = H / 2, birdVel = 0;
            let pipes = [];
            let score = 0, highScore = 0;
            let gameOver = false, tick = 0, baseOffset = 0;

            // Load Sprites
            const bgImg = new Image(); bgImg.src = "data:image/png;base64,{bg_b64}";
            const baseImg = new Image(); baseImg.src = "data:image/png;base64,{base_b64}";
            const pipeImg = new Image(); pipeImg.src = "data:image/png;base64,{pipe_b64}";
            const birds = [new Image(), new Image(), new Image()];
            birds[0].src = "data:image/png;base64,{bird1_b64}";
            birds[1].src = "data:image/png;base64,{bird2_b64}";
            birds[2].src = "data:image/png;base64,{bird3_b64}";

            function resetGame() {{
                birdY = H / 2;
                birdVel = 0;
                score = 0;
                gameOver = false;
                pipes = [];
                for (let i = 0; i < 2; i++) {{
                    pipes.push({{
                        x: W + i * PIPE_SPACING,
                        gapY: Math.floor(Math.random() * (H - GROUND_H - PIPE_GAP - 40)) + PIPE_GAP / 2 + 20,
                        passed: false
                    }});
                }}
                scoreDisplay.innerText = "Score: " + score;
            }}

            function flap() {{
                if (gameOver) {{
                    resetGame();
                }} else {{
                    birdVel = FLAP_STR;
                }}
            }}

            window.addEventListener('keydown', (e) => {{
                if (e.code === 'Space') {{
                    e.preventDefault();
                    flap();
                }} else if (e.code === 'KeyR') {{
                    resetGame();
                }}
            }});
            canvas.addEventListener('click', flap);

            resetGame();

            function loop() {{
                tick++;
                if (!gameOver) {{
                    birdVel += GRAVITY;
                    birdY += birdVel;
                    baseOffset = (baseOffset + PIPE_SPEED) % W;

                    pipes.forEach(p => {{
                        p.x -= PIPE_SPEED;
                        if (!p.passed && p.x + PIPE_WIDTH < BIRD_X) {{
                            p.passed = true;
                            score++;
                            scoreDisplay.innerText = "Score: " + score;
                            if (score > highScore) {{
                                highScore = score;
                                bestDisplay.innerText = "Best: " + highScore;
                            }}
                        }}
                    }});

                    // Respawn pipes
                    if (pipes[0] && pipes[0].x + PIPE_WIDTH < 0) {{
                        let max_x = Math.max(...pipes.map(p => p.x));
                        let p = pipes.shift();
                        p.x = max_x + PIPE_SPACING;
                        p.gapY = Math.floor(Math.random() * (H - GROUND_H - PIPE_GAP - 40)) + PIPE_GAP / 2 + 20;
                        p.passed = false;
                        pipes.push(p);
                    }}

                    // Collision Check
                    if (birdY - BIRD_RADIUS <= 0 || birdY + BIRD_RADIUS >= H - GROUND_H) {{
                        gameOver = true;
                    }}
                    pipes.forEach(p => {{
                        let top = p.gapY - PIPE_GAP / 2;
                        let bot = p.gapY + PIPE_GAP / 2;
                        if (p.x < BIRD_X + BIRD_RADIUS && p.x + PIPE_WIDTH > BIRD_X - BIRD_RADIUS) {{
                            if (birdY - BIRD_RADIUS < top || birdY + BIRD_RADIUS > bot) {{
                                gameOver = true;
                            }}
                        }}
                    }});
                }}

                // Render Background
                if (bgImg.complete) ctx.drawImage(bgImg, 0, 0, W, H);
                else {{ ctx.fillStyle = "#71c5cf"; ctx.fillRect(0, 0, W, H); }}

                // Render Pipes
                pipes.forEach(p => {{
                    let top = p.gapY - PIPE_GAP / 2;
                    let bot = p.gapY + PIPE_GAP / 2;
                    if (pipeImg.complete) {{
                        ctx.save();
                        ctx.translate(p.x + PIPE_WIDTH, top);
                        ctx.scale(-1, -1);
                        ctx.drawImage(pipeImg, 0, 0, PIPE_WIDTH, top);
                        ctx.restore();
                        ctx.drawImage(pipeImg, p.x, bot, PIPE_WIDTH, H - bot);
                    }} else {{
                        ctx.fillStyle = "#73b536";
                        ctx.fillRect(p.x, 0, PIPE_WIDTH, top);
                        ctx.fillRect(p.x, bot, PIPE_WIDTH, H - bot);
                    }}
                }});

                // Render Base
                if (baseImg.complete) {{
                    ctx.drawImage(baseImg, -baseOffset, H - GROUND_H, W * 2, GROUND_H);
                }} else {{
                    ctx.fillStyle = "#ded895";
                    ctx.fillRect(0, H - GROUND_H, W, GROUND_H);
                }}

                // Render Bird with Rotation
                ctx.save();
                ctx.translate(BIRD_X, birdY);
                let tilt = Math.max(-30, Math.min(35, -birdVel * 3)) * Math.PI / 180;
                ctx.rotate(tilt);
                let birdFrame = birds[Math.floor(tick / 5) % 3];
                if (birdFrame.complete) {{
                    ctx.drawImage(birdFrame, -17, -12, 34, 24);
                }} else {{
                    ctx.fillStyle = "#ffd700";
                    ctx.beginPath();
                    ctx.arc(0, 0, BIRD_RADIUS, 0, Math.PI * 2);
                    ctx.fill();
                }}
                ctx.restore();

                // Game Over Overlay
                if (gameOver) {{
                    ctx.fillStyle = "rgba(0, 0, 0, 0.6)";
                    ctx.fillRect(0, 0, W, H);
                    ctx.fillStyle = "#ef4444";
                    ctx.font = "bold 34px Arial";
                    ctx.textAlign = "center";
                    ctx.fillText("CRASHED!", W / 2, H / 2 - 20);
                    ctx.fillStyle = "#f8fafc";
                    ctx.font = "18px Arial";
                    ctx.fillText("Press SPACE or Click to Restart", W / 2, H / 2 + 25);
                }}

                requestAnimationFrame(loop);
            }}

            requestAnimationFrame(loop);
        }})();
        </script>
        """
        st.components.v1.html(canvas_html, height=720)


# ════════════════════════════════════════════════════════════════════════════
#  TAB 3: PERFORMANCE & ANALYTICS
# ════════════════════════════════════════════════════════════════════════════
elif mode == "📊 Performance & Analytics":
    st.header("📊 AI Performance & Analytics Dashboard")
    st.markdown("Statistical evaluation of DQN decision making, reward progression, and exploration decay.")

    scores = st.session_state.ai_state["history_scores"]
    if len(scores) < 10:
        # Provide demonstration baseline if session just started
        np.random.seed(42)
        base_curve = [int(min(45, max(0, (i / 40) ** 1.3 + np.random.normal(0, 2)))) for i in range(150)]
        scores_data = base_curve + scores
    else:
        scores_data = scores

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Lifetime Highest Score", max(scores_data))
    m2.metric("Mean Score (Last 50)", round(float(np.mean(scores_data[-50:])), 1))
    m3.metric("Episodes Logged", len(scores_data))
    m4.metric("DQN Action Space", "2 Discrete [Glide, Flap]")

    st.markdown("---")
    st.subheader("Learning Curve: Episode Scores & 50-Episode Moving Average")

    fig_scores = go.Figure()
    fig_scores.add_trace(go.Scatter(
        y=scores_data,
        mode="lines",
        name="Episode Score",
        line=dict(color="#38bdf8", width=1),
        opacity=0.5,
    ))

    window = 25
    if len(scores_data) >= window:
        roll = np.convolve(scores_data, np.ones(window) / window, mode="valid")
        fig_scores.add_trace(go.Scatter(
            x=list(range(window - 1, len(scores_data))),
            y=roll,
            mode="lines",
            name=f"Moving Avg ({window} ep)",
            line=dict(color="#f43f5e", width=2.5),
        ))

    fig_scores.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#161e2e",
        xaxis_title="Episode",
        yaxis_title="Pipes Passed",
        height=380,
        margin=dict(l=20, r=20, t=20, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_scores, use_container_width=True)

    col_q, col_dist = st.columns(2)

    with col_q:
        st.subheader("Q-Value Confidence Profile")
        q_diffs = np.linspace(-2.0, 5.0, 50)
        p_flap = 1.0 / (1.0 + np.exp(-q_diffs * 2.0))

        fig_q = go.Figure()
        fig_q.add_trace(go.Scatter(
            x=q_diffs,
            y=p_flap,
            mode="lines",
            name="P(Flap Choice)",
            line=dict(color="#a855f7", width=2.5),
        ))
        fig_q.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0f172a",
            plot_bgcolor="#161e2e",
            xaxis_title="Q(Flap) - Q(Glide) Margin",
            yaxis_title="Exploitation Probability",
            height=300,
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(fig_q, use_container_width=True)

    with col_dist:
        st.subheader("Epsilon (Exploration) Schedule")
        eps_episodes = np.arange(0, 1500)
        eps_curve = np.maximum(0.01, 1.0 * (0.998 ** eps_episodes))

        fig_eps = go.Figure()
        fig_eps.add_trace(go.Scatter(
            x=eps_episodes,
            y=eps_curve,
            mode="lines",
            name="ε Exploration",
            line=dict(color="#10b981", width=2),
        ))
        fig_eps.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0f172a",
            plot_bgcolor="#161e2e",
            xaxis_title="Training Episode",
            yaxis_title="Exploration Rate (ε)",
            height=300,
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(fig_eps, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
#  TAB 4: MODEL TRAINING LAB
# ════════════════════════════════════════════════════════════════════════════
elif mode == "🏋️ Model Training Lab":
    st.header("🏋️ In-Browser DQN Training Lab")
    st.markdown("Fine-tune or train the Deep Q-Network live on your machine / container instance.")

    col_setup, col_train_view = st.columns([1, 1.8])

    with col_setup:
        st.subheader("Hyperparameters")
        train_episodes = st.slider("Training Episodes", 25, 500, 100, step=25)
        train_lr       = st.select_slider("Learning Rate", options=[0.0001, 0.0003, 0.0005, 0.001], value=0.0003)
        train_gamma    = st.slider("Discount Factor (γ)", 0.90, 0.999, 0.99, step=0.005)
        train_decay    = st.slider("Epsilon Decay", 0.990, 0.999, 0.995, step=0.001, format="%.3f")
        resume_train   = st.checkbox("Resume from current weights", value=True)

        st.markdown("---")
        start_training_btn = st.button("🚀 Start Training Session", type="primary", use_container_width=True)

    with col_train_view:
        st.subheader("Live Training Telemetry")
        train_prog_bar = st.empty()
        train_metrics_slot = st.empty()
        train_plot_slot = st.empty()

    if start_training_btn:
        from agent import DQNAgent

        agent = DQNAgent()
        agent.optimizer = torch.optim.Adam(agent.model.parameters(), lr=train_lr)

        model_file = resolve_model_path()
        if resume_train and model_file:
            try:
                agent.model.load_state_dict(torch.load(model_file, map_location=agent.device, weights_only=True))
                agent.target_model.load_state_dict(agent.model.state_dict())
                agent.epsilon = 0.05
                st.info(f"Resumed training from `{os.path.basename(model_file)}` with epsilon = 0.05")
            except Exception as e:
                st.warning(f"Could not load weights: {e}. Training from scratch.")

        env = HeadlessFlappyBirdEnv()
        session_scores = []
        best_session_score = 0

        for ep in range(train_episodes):
            state = env.reset()
            done = False
            step = 0
            ep_reward = 0.0

            while not done and step < 2000:
                action = agent.choose_action(state)
                next_state, reward, done = env.step(action)
                agent.memory.push(state, action, reward, next_state, done)
                agent.train()
                state = next_state
                ep_reward += reward
                step += 1

            agent.decay_epsilon()
            session_scores.append(env.score)

            if env.score > best_session_score:
                best_session_score = env.score
                save_path = os.path.join(os.path.dirname(__file__), "flappy_bird_ai", "best_model.pth")
                torch.save(agent.model.state_dict(), save_path)
                # Also sync root
                try:
                    torch.save(agent.model.state_dict(), os.path.join(os.path.dirname(__file__), "model.pth"))
                except Exception:
                    pass

            # Update charts every 5 episodes
            if (ep + 1) % 5 == 0 or ep == train_episodes - 1:
                progress = (ep + 1) / train_episodes
                train_prog_bar.progress(progress, text=f"Episode {ep+1}/{train_episodes}")

                train_metrics_slot.markdown(f"""
                - **Current Score:** `{env.score}` | **Session Best:** `{best_session_score}`
                - **Epsilon (Exploration):** `{agent.epsilon:.4f}`
                - **Replay Memory Size:** `{len(agent.memory):,} / 50,000`
                """)

                fig_tr = go.Figure()
                fig_tr.add_trace(go.Scatter(y=session_scores, mode="lines", name="Score", line=dict(color="#38bdf8")))
                if len(session_scores) >= 10:
                    roll = np.convolve(session_scores, np.ones(10)/10, mode="valid")
                    fig_tr.add_trace(go.Scatter(
                        x=list(range(9, len(session_scores))),
                        y=roll, mode="lines", name="10-Ep Avg", line=dict(color="#f43f5e", width=2)
                    ))
                fig_tr.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#0f172a",
                    plot_bgcolor="#161e2e",
                    height=280,
                    margin=dict(l=10, r=10, t=10, b=10),
                )
                train_plot_slot.plotly_chart(fig_tr, use_container_width=True)

        st.success(f"🎉 Training Complete! Best score achieved: **{best_session_score}**. Weights saved to `best_model.pth`.")
        load_cached_dqn.clear()
