# Game AI Lab — reinforcement-learning playground

A playable Snake environment and Q-learning training studio. Train an agent across reproducible episodes, inspect a replay and learning curve, compare experiments, save a policy artifact, and evaluate the greedy policy across fresh games.

## Capabilities

- Headless Snake-v1 environment with configurable board size, seeded episodes, three relative actions, and an 11-bit safety/food-direction observation.
- Tabular Q-learning with adjustable learning rate, discount factor, epsilon exploration/decay, reward shaping, and checkpointing.
- FastAPI background training with progress snapshots, stop controls, experiment history, policy status/evaluation, API docs, and Prometheus metrics.
- SQLite WAL training history and JSON policy persistence.
- Responsive React/Vite training studio with live replay board, reward/score trends, experiment history, and parameter controls.
- Docker Compose deployment starter with separate API and console services.

This starter focuses on a small deterministic environment to make the training loop inspectable. It is not a general-purpose Gymnasium integration or a production-scale deep RL stack. A single API process owns the in-memory training worker; use a proper job queue and isolated workers for multiple concurrent runs or large workloads.

## Run locally

Python 3.12+ and Node.js 22+ recommended.

### API

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn src.main:app --host 0.0.0.0 --port 8000
```

### React training console

```sh
cd web
npm install
npm run dev
```

Open `http://localhost:5173`. The console connects to `http://localhost:8000` by default; override with `VITE_API_URL`. Configure an API bearer token using `GAMEAI_API_KEY` on the API and `VITE_API_KEY` only for local/private builds. In shared deployments, prefer an identity proxy or short-lived token exchange. CORS defaults to the Vite origin; set `GAMEAI_CORS_ORIGINS` to exact production origins.

## Training workflow

1. Start a run in the studio and set episodes, board size, learning rate (`α`), discount (`γ`), and epsilon decay.
2. The training worker uses seeded episodes and reward shaping: +10 for food, −10 for collision, and −0.01 per step. State has 11 binary features, producing at most 2,048 states and three relative actions (left/straight/right).
3. Watch rolling reward, food score, epsilon, and sampled replay frames; stop is cooperative and ends after the current episode.
4. A completed run writes `models/q-policy.json`. Evaluate the greedy policy through the API to compare performance on fresh seeds.

The tabular state abstraction is intentionally compact; an agent may fail to generalize to larger or altered environments. Validate across many seeds and board sizes, compare to a baseline policy, and version policy artifacts with settings and results before using the policy elsewhere.

## API

- `POST /v1/training` — start training with JSON `{ "config": { "episodes": 400, "board_size": 12, "learning_rate": 0.12, "discount": 0.92, "epsilon": 1, "epsilon_min": 0.04, "epsilon_decay": 0.995, "seed": 42 } }`.
- `GET /v1/training?limit=20` — list recent experiment runs.
- `GET /v1/training/{run_id}` — inspect progress and latest episode replay.
- `POST /v1/training/{run_id}/stop` — request a graceful stop.
- `GET /v1/policy` — check for a saved policy.
- `POST /v1/policy/evaluate` — evaluate across fresh seeded games.
- `GET /health/live`, `GET /health/ready`, `GET /metrics`, `GET /docs`.

## Containers

```sh
cp .env.example .env
docker compose up --build -d
```

Console runs at `http://localhost:5173`; API at `http://localhost:8000`. Persist `data/` and `models/`; set `VITE_API_URL` to a browser-reachable API origin when deployed behind a separate ingress. The Compose file is a single-node starter; add TLS, secret management, backups, monitoring, and queue-based workers before hosting untrusted workloads.
