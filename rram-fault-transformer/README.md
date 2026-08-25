# RRAM Fault Distribution Transformer

A conditional transformer that generates realistic fault distributions for
RRAM crossbar arrays, based on physical defect models (Kannan et al., IEEE
TCAD 2015), to replace random fault injection when stress-testing the
fault-tolerant framework from Marchisio et al. (IEEE TCAS-II 2022).

## Status

Data generation pipeline (`data/`) is implemented. Model, training, and
evaluation stages are next — see `rram-fault-transformer-prompt.md` in the
project root for the full spec and implementation order.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quickstart

```bash
python scripts/generate_data.py --num-samples 1000 --rows 16 --cols 16
```

## Layout

- `data/` — fault models, crossbar representation, synthetic generator, PyTorch dataset
- `model/` — transformer architecture, embeddings, output heads
- `training/` — training loop, losses, metrics
- `evaluation/` — visualization, comparison, TCAS-II validation
- `scripts/` — CLI entry points
- `config.py` — all hyperparameters
