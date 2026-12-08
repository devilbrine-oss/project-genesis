# Project Genesis

Experimental artificial-life and reinforcement-learning simulation where an initially untrained creature learns to explore and survive in a 2D physics world.

## Current Status: Phase 3 & 4 — Autonomous RL Learning & Persistence

Implemented:
- **Phase 1 (Environment):** Modular 2D Pymunk physics world (`genesis/physics.py`), energy/survival system (`genesis/world.py`), and Pygame live visualization (`genesis/renderer.py`).
- **Phase 2 (Creature & Gymnasium):** Local creature sensors (`genesis/sensors.py`) and `GenesisEnv` (`genesis/env.py`) with `Discrete(4)` actions and `Box(-1.0, 1.0, shape=(18,))` observations.
- **Phase 3 (Learning):** Randomly initialized PPO neural network via Stable-Baselines3 & PyTorch (`genesis/trainer.py`) with live performance graph in Pygame.
- **Phase 4 (Memory & Persistence):** SQLite experiment & episode tracking (`genesis/storage.py`) plus automatic policy checkpointing and `--resume` support.
- **Phase 5 (Evaluation):** Baseline vs trained comparison and unfamiliar-layout generalization tests (`genesis/eval.py`, `--evaluate`).
- **Phase 6 (Controlled Self-Improvement):** Bounded RL hyperparameter proposals (`genesis/self_improve.py`), isolated sandbox testing, and explicit human supervisor approval (`--propose`, `--test-proposal`, `--approve-proposal`, `--reject-proposal`).
- **Docker Isolation:** Non-privileged `Dockerfile` (non-root `genesis` user, headless SDL).

## Setup & Execution

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run autonomous RL training (with live Pygame window):

```powershell
.\.venv\Scripts\python.exe main.py
```

Resume training from the latest checkpoint and SQLite history:

```powershell
.\.venv\Scripts\python.exe main.py --resume
```

Run headless RL training:

```powershell
.\.venv\Scripts\python.exe main.py --headless --timesteps 5000 --seed 42
```

Run Phase 5 evaluation (standard vs unfamiliar layouts):

```powershell
.\.venv\Scripts\python.exe main.py --evaluate --eval-episodes 5 --seed 42
```

Run Phase 6 controlled self-improvement (propose -> isolated test -> human approval):

```powershell
.\.venv\Scripts\python.exe main.py --propose
.\.venv\Scripts\python.exe main.py --test-proposal 1
.\.venv\Scripts\python.exe main.py --list-proposals
.\.venv\Scripts\python.exe main.py --approve-proposal 1
```

Run tests:

```powershell
.\.venv\Scripts\pytest.exe -v
```

### Docker (Isolated Execution)

Build and run in non-privileged, network-isolated mode with CPU and RAM limits:

```powershell
docker build -t project-genesis .
docker run --rm --network=none --cpus=1.0 --memory=512m project-genesis
docker run --rm --network=none --cpus=1.0 --memory=512m project-genesis pytest -v
```
