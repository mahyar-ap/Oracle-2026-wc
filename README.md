# Oracle-WC26

**Can we forecast World Cup match outcomes before kickoff — and trust the probabilities against live prediction markets?**

Oracle-WC26 is a leakage-safe, three-way football match outcome forecasting system built for the 2026 FIFA World Cup — the first 48-team, 104-match, three-host-nation edition of the tournament. Rather than optimizing purely for accuracy, this project asks whether a small neural network can produce *calibrated* pre-match probabilities: outputs where "70% confident" actually means right ~70% of the time.

## What it does

- Outputs strict pre-kickoff **P(Home Win) / P(Draw) / P(Away Win)** probabilities for football matches
- Compares a baseline CNN + attention model against an enhanced architecture (**+all_cheap+GNN-A**) that adds head-to-head history, Elo ratings, market-implied draw probability, and fixed spectral team-graph embeddings
- Benchmarks model probabilities against real WC2026 opening betting odds on 100 matched fixtures
- Runs a full compliance audit suite: leakage checks, chronological walk-forward validation, calibration error (ECE), and perturbation stability

## Key results

| Metric | Baseline | GNN-A |
|---|---|---|
| Holdout accuracy | 36.3% | 58.0% |
| Holdout Brier score (↓ better) | 0.219 | 0.190 |
| Max confidence | 36.9% | 78.7% |
| Calibration (ECE, 10-bin) | — | 0.0204 |

- **Beats naive baselines and weak public literature benchmarks**, but is honest about **not beating the betting market** (60% vs. 66% accuracy on matched WC2026 fixtures)
- Identifies and explains a **structural draw-prediction ceiling** in the underlying data, not just a model limitation

## Design principles

- Chronological train/val/test splits — no peeking at the future
- Small network (~37K params) trained on ~7K labelled matches to avoid overfitting
- Every architectural addition is independently ablatable via config flags
- Emphasis on *explainable* probabilities over leaderboard-chasing accuracy

---
*Parham Moshashaei & Mahyar MohammadAlipour — Sharif University of Technology, July 2026*
