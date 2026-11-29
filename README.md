# 🐦 Flappy Bird AI — Deep Q-Network Web Application

A full-stack Reinforcement Learning web application featuring an autonomous **Deep Q-Network (DQN)** agent and an interactive 60 FPS playable arcade mode, designed for seamless deployment on **Streamlit Community Cloud**.

---

## 🌟 Key Features

1. **🤖 Autonomous AI Gameplay**:
   - Watch the trained Deep Q-Network agent play Flappy Bird in real time.
   - Interactive simulation controls: **Start**, **Pause**, **Resume**, **Restart**.
   - Adjustable simulation speeds: `0.5x`, `1.0x (Normal)`, `1.5x`, `2.0x (Fast)`, `3.0x (Ultra)`.
   - Live decision telemetry: Real-time Q-values ($Q(\text{glide})$ vs $Q(\text{flap})$), flight altitude, vertical pipe offset, and action badges (`🚀 FLAP` / `🪂 GLIDE`).

2. **🎮 Zero-Latency Human Arcade Mode**:
   - Play Flappy Bird directly in your browser with zero network lag.
   - Built on an embedded HTML5 Canvas with native hardware acceleration (`requestAnimationFrame`).
   - Browser keyboard controls: **Spacebar** / **Click** to flap, **R** to restart.
   - Exact matching physics: same gravity (`0.5`), jump impulse (`-6.0`), pipe speed (`3`), and pipe gap (`180`).

3. **📊 Performance & Analytics Dashboard**:
   - Interactive Plotly visualizations for lifetime learning curves and score progression.
   - 25-episode and 50-episode moving average trends.
   - Q-value decision margin analysis and exploration schedule ($\epsilon$-decay).

4. **🏋️ In-Browser Model Training Lab**:
   - Fine-tune or retrain the DQN agent directly from the web interface.
   - Interactive hyperparameter tuning (Episodes, Learning Rate, Discount Factor $\gamma$, Epsilon Decay).
   - Live telemetry and checkpoint auto-saving to `best_model.pth`.

---

## 🏗️ Repository Architecture

```
AI_GAME_TRAINER/
├── streamlit_app.py              # Main Streamlit web application & UI dashboard
├── game_engine.py                # Headless Flappy Bird environment (pure Python + Pillow)
├── requirements.txt              # Cloud-ready dependencies (no desktop Pygame needed)
├── model.pth                     # Pre-trained DQN model weights
├── .streamlit/
│   └── config.toml               # Custom dark theme & server configurations
└── flappy_bird_ai/               # Core Reinforcement Learning package (preserved intact)
    ├── agent.py                  # DQNAgent class (epsilon-greedy, experience replay, Bellman updates)
    ├── model.py                  # PyTorch Deep Q-Network MLP architecture (6 -> 128 -> 128 -> 2)
    ├── memory.py                 # ReplayBuffer memory (50k transition capacity)
    ├── config.py                 # Hyperparameters & RL training constants
    ├── environment.py            # Desktop Pygame environment (for local CLI use)
    ├── human_vs_ai.py            # Desktop split-screen comparison (for local CLI use)
    ├── train.py                  # Standalone CLI training script
    ├── main.py                   # Desktop CLI entry point
    ├── best_model.pth            # High-score model weights
    └── assets/sprites/           # Original Flappy Bird sprite assets (pipes, birds, backgrounds)
```

---

## 🔬 Deep Q-Network (DQN) Specifications

| Component | Implementation |
|---|---|
| **Input State (6 features)** | 1. Normalized Bird $Y$ (`bird_y / 600`)<br>2. Normalized Velocity (`(vel + 10) / 20`)<br>3. Horizontal distance to next pipe (`(pipe_x - 50) / 400`)<br>4. Vertical distance to gap center (`(bird_y - gap_y) / 600`)<br>5. Distance to upper pipe edge (`(bird_y - pipe_top) / 600`)<br>6. Distance to lower pipe edge (`(pipe_bot - bird_y) / 600`) |
| **Action Space (2 discrete)** | `0`: Glide (let gravity pull bird down)<br>`1`: Flap (apply $-6.0\text{ px}$ upward impulse) |
| **Neural Network** | 3-Layer MLP: `Linear(6, 128)` → `ReLU` → `Linear(128, 128)` → `ReLU` → `Linear(128, 2)` (18,434 total parameters) |
| **Optimization** | Smooth L1 Loss (Huber Loss) with Adam Optimizer ($\alpha = 0.0003$, $\gamma = 0.99$) |
| **Stability** | Target Network updated periodically every 500 training steps |

---

## 🚀 Running Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/ahmedxx17/AI_FlappyBird.git
   cd AI_FlappyBird
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit application:**
   ```bash
   streamlit run streamlit_app.py
   ```
   The application will automatically open in your default browser at `http://localhost:8501`.

---

## ☁️ Deploying to Streamlit Community Cloud

1. Push your repository to GitHub:
   ```bash
   git add .
   git commit -m "Deploy polished Flappy Bird AI app"
   git push origin main
   ```

2. Visit **[share.streamlit.io](https://share.streamlit.io)** and sign in with GitHub.
3. Click **"New app"** (or **"Create app"**).
4. Fill in the deployment form:
   - **Repository:** `ahmedxx17/AI_FlappyBird`
   - **Branch:** `main`
   - **Main file path:** `streamlit_app.py`
5. Click **"Deploy!"** 🚀

> **Cloud Compatibility Guarantee:**
> - Runs completely headlessly without desktop display servers (X11/Wayland).
> - Uses `@st.cache_resource` for single-instance PyTorch model loading.
> - Compatible with CPU-only cloud instances.
