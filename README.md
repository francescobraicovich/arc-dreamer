# arc-dreamer

Chapter 03 of [**Solving ARC with Deep Reinforcement Learning**](https://francescobraicovich.github.io/arc-agi-with-rl/): a simplified Dreamer-style actor-critic trained inside the frozen compositional world model of [`arc-world-model`](https://github.com/francescobraicovich/arc-world-model), benchmarked against the same agent trained directly in the interpreter.

**Author:** Francesco Braicovich · Hephaestus Applied AI

## Series repositories

| Chapter | Repository | Description |
|---|---|---|
| Essay & interactive demos | [`arc-agi-with-rl`](https://github.com/francescobraicovich/arc-agi-with-rl) | Four-page interactive writeup ([live site](https://francescobraicovich.github.io/arc-agi-with-rl/)) |
| 01 / The Environment | [`arc-environment`](https://github.com/francescobraicovich/arc-environment) | Symbolic DSL, grid RL environment, Wolpertinger agent, original report |
| 02 / The World Model | [`arc-world-model`](https://github.com/francescobraicovich/arc-world-model) | Deterministic DSL (`arc3/`), compositional world model, reward head & gradient search |
| **03 / The Dreamer** | **`arc-dreamer`** (this repo) | Dreamer-style actor-critic trained inside the frozen world model |

## Setup & verification

Clone [`arc-world-model`](https://github.com/francescobraicovich/arc-world-model) alongside this repository (or set `WORLD_MODEL_ROOT` and `ARC3_ROOT`):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q tests/
```

The test suite loads a world-model checkpoint and data slice; override their paths with `ARC3_DREAMER_TEST_RUN` and `ARC3_DREAMER_TEST_DATA`. On Apple Silicon with `torch==2.4`, train on CPU (`configs/d2_laptop.yaml` / `configs/d3_laptop.yaml`).

## Layout

- `arc3_dreamer/world.py` — `ModelWorld` (frozen world model split into three staged calls) and `InterpreterWorld` (identical interface backed by `arc3`)
- `arc3_dreamer/actor.py`, `critic.py`, `core.py` — chained compositional actor, 2,070-way flat baseline, critic, λ-returns, two-hot symlog, and slow target critic
- `arc3_dreamer/train.py`, `evaluate.py` — unified training loop (`world: model` for dreaming, `world: interpreter` for the control arm) and evaluation by depth
- `arc3_dreamer/env.py`, `reward.py`, `interp_pool.py`, `paths.py` — batched environment, reward v1, multiprocessing interpreter pool, and sibling-repo loader
- `configs/` — YAML configurations for laptop and cluster runs (control arm `d2*` and dreaming `d3*`)
- `scripts/`, `slurm/` — evaluation, reporting, benchmarking, and cluster job scripts
- `results/` — recorded JSON/JSONL evaluation outputs for reported runs
- `docs/architecture.md`, `docs/architecture.svg` — architecture overview and diagram
- `tests/` — unit and integration test suite (36 tests)

## Quickstart

```bash
# Train the dreaming agent inside the frozen world model
python -m arc3_dreamer.train --config configs/d3_laptop.yaml

# Train the interpreter control arm
python -m arc3_dreamer.train --config configs/d2_laptop.yaml
```

## Licence

MIT License.
