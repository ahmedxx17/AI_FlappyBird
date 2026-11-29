# 🐦 Flappy Bird — AI Game Trainer

A Deep Q-Network (DQN) agent that learns to play Flappy Bird, served as a **Streamlit web app**.

## Features
- 🏋️ **Train** the DQN agent live in the browser with adjustable hyperparameters
- 👁️ **Watch** the trained AI play in real-time (PIL-rendered, no pygame required)
- 📈 **Live Plotly charts** tracking score and rolling average during training
- 💾 **Model persistence** — best model auto-saved; resume training anytime

## Project Structure
```
AI_GAME_TRAINER/
├── streamlit_app.py          ← Main Streamlit app (entry point)
├── requirements.txt          ← Python dependencies
├── .streamlit/
│   └── config.toml           ← Streamlit theme config
└── flappy_bird_ai/
    ├── assets/sprites/       ← Game sprite images
    ├── agent.py              ← DQN Agent
    ├── environment.py        ← Game environment (pygame, local only)
    ├── model.py              ← Neural network
    ├── memory.py             ← Replay memory
    ├── config.py             ← Hyperparameters
    ├── train.py              ← CLI training loop
    ├── main.py               ← CLI entry point
    └── model.pth             ← Saved model weights
```

## Quick Start (Local)

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy to Streamlit Community Cloud

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app** → select your repo
4. Set **Main file path** to `streamlit_app.py`
5. Click **Deploy** 🚀

> **Note:** `pygame` is **not** required for the Streamlit app. The app renders frames using PIL/Pillow entirely headlessly.

## How It Works

The agent uses **Deep Q-Learning (DQN)**:

| Component | Description |
|---|---|
| State | 6 features: bird Y, velocity, pipe distance, gap alignment |
| Actions | `0` = do nothing, `1` = flap |
| Reward | +1 per pipe passed, −1 on death, +0.01 per alive frame |
| Network | 3-layer MLP (128 hidden units) with ReLU activations |
| Memory | Experience replay buffer (50k capacity) |
| Training | Bellman equation + Huber loss + Adam optimizer |
