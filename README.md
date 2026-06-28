# World Cup Outcome Prediction with TabPFN

Predict international football (soccer) match outcomes (home win / draw / away win) using
[TabPFN](https://github.com/PriorLabs/TabPFN) via the
[tabpfn-client](https://github.com/PriorLabs/tabpfn-client), built for Prior Labs'
[World Cup Game Outcome Prediction competition](https://ux.priorlabs.ai/worldcup).

This repository bundles two things:

1. **Scrapers** (`scrapers/`) that snapshot two external strength signals — the FIFA world
   ranking and Transfermarkt squad market values — into `data/`.
2. **A predictor** (`football_predictions/`) that downloads the full international match
   history, engineers leakage-free features (including a from-scratch Poisson
   match-randomness layer), backtests on the previous month, and predicts upcoming fixtures.

It builds on the Prior Labs baseline (rolling form + head-to-head + rest), replaces the
home-grown Elo with the official FIFA ranking, and adds a match-randomness layer. As a sanity
check, the Poisson probabilities *alone* (no TabPFN) score ~59.6% accuracy / 0.90 log-loss on
post-2014 matches.

## Pipeline

```mermaid
flowchart LR
    fifa["FIFA ranking API"] --> scrapeFifa["scrapers/scrape_fifa_ranking.py"]
    tm["Transfermarkt"] --> scrapeMv["scrapers/scrape_market_values.py"]
    scrapeFifa --> dataDir["data/ snapshots"]
    scrapeMv --> dataDir
    martj42["martj42/international_results"] --> results["data/results.csv (auto-downloaded)"]
    dataDir --> features["features.py (leakage-free pass)"]
    results --> features
    features --> predict["predict.py (TabPFN backtest + predict)"]
    predict --> out["outputs/predictions_YYYYMMDD.csv"]
```

## Project layout

```
.
├── football_predictions/   # prediction code
│   ├── predict.py          # entry point: backtest + predict fixtures
│   ├── features.py         # leakage-free feature builder
│   └── confederations.py   # team -> FIFA confederation map
├── scrapers/               # optional input-snapshot scrapers
│   ├── scrape_fifa_ranking.py
│   └── scrape_market_values.py
├── data/                   # input snapshots (results.csv auto-downloaded, gitignored)
├── outputs/                # predictions + feature-matrix dumps (gitignored)
├── requirements.txt
└── .env.example
```

## Setup

```bash
git clone <your-fork-url> world-cup-prediction
cd world-cup-prediction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Authentication

TabPFN runs through `tabpfn-client`, which needs an account/token from
[priorlabs.ai](https://www.priorlabs.ai). Two options:

- **Interactive** (default): leave `TABPFN_API_KEY` unset and the client opens a browser
  login on first use.
- **Non-interactive** (CI/cron): copy `.env.example` to `.env`, set `TABPFN_API_KEY`, and
  `export TABPFN_API_KEY=...` before running. `predict.py` reads it and calls
  `set_access_token` automatically.

> The `.env` file is gitignored. Never commit real tokens.

## Run

All commands are run **from the repository root** so the `data/` and `outputs/` relative
paths resolve correctly.

```bash
python football_predictions/predict.py
```

This will:

1. Download the full international results dataset (~47,000 matches) to `data/results.csv` on
   first run (use `--refresh` to re-download).
2. Build features in a single chronological pass (no leakage).
3. Backtest on the previous calendar month and print accuracy + log-loss.
4. Train on up to 10,000 recent matches and predict all upcoming fixtures.
5. Save predictions to `outputs/predictions_YYYYMMDD.csv` and print them.

Refresh the dataset from source before predicting:

```bash
python football_predictions/predict.py --refresh
```

### Refreshing the strength snapshots (optional)

The FIFA-ranking and market-value snapshots in `data/` are static. To regenerate them:

```bash
python scrapers/scrape_fifa_ranking.py        # -> data/fifa_world_ranking_YYYYMMDD.csv
python scrapers/scrape_market_values.py        # -> data/national_team_market_values_YYYYMMDD.csv
```

`predict.py` auto-picks the most recent dated file of each kind in `data/`.

### Example output

```
Latest game in dataset: 2026-06-14
Backtest 2026-05 (87 matches): accuracy 59%, log-loss 0.861
142 fixture predictions -> outputs/predictions_20260616.csv

  2026-06-18           Argentina vs Australia   -> home_win   H  72% | D  17% | A  11%
  2026-06-18              France vs Morocco      -> home_win   H  61% | D  23% | A  16%
  ...
```

## Configuration

All configuration is via environment variables (see `.env.example`):

| Variable | Default | Description |
|---|---|---|
| `TABPFN_API_KEY` | _(unset)_ | TabPFN token; if unset, interactive login is used |
| `RESULTS_CSV` | `data/results.csv` | Match-history dataset path (auto-downloaded if missing) |
| `FIFA_WORLD_RANKING_CSV` | `data/fifa_world_ranking.csv` | FIFA snapshot; falls back to latest `fifa_world_ranking_*.csv` in the same dir |
| `MARKET_VALUES_CSV` | `data/national_team_market_values.csv` | Market-value snapshot; falls back to latest `national_team_market_values_*.csv` |
| `OUTPUT_DIR` | `outputs` | Where predictions and feature-matrix dumps are written |
| `TRAIN_START` | `2014-01-01` | Earliest match used for training/backtest |
| `MAX_TRAIN` | `10000` | Max (most recent) matches fed to TabPFN |

Scraper variables: `OUT_CSV`, `GENDER` (1 men / 2 women, FIFA), `MAX_PAGES`, `REQUEST_DELAY`,
`REQUEST_TIMEOUT`.

## How the model works

### Strength signal: FIFA ranking (not Elo)

The official **FIFA ranking points** replace the home-grown Elo as the strength signal, read
from the `scrape_fifa_ranking.py` output (`rank,country,country_code,confederation,points`).
Country names are normalized to the results-dataset naming (e.g. `IR Iran` -> `Iran`,
`Korea Republic` -> `South Korea`, `USA` -> `United States`). It is a **current snapshot**, so
teams outside it — and every team in pre-snapshot matches — get `0`. The dynamic strength used
to build the expected-goals lambdas instead comes from an online Poisson attack/defense rating,
which stays fully time-varying and leakage-free.

### Match-randomness layer

- **Match openness (`lambda_total`)** — how decisive vs draw-prone a matchup is, an axis a
  1-D rating cannot express.
- **Expected goals (`lambda_home`, `lambda_away`)** from an online log-space Poisson
  attack/defense rating (predict-then-update, so leakage-free; ratings shrink toward the pool
  average when `N` is small).
- **Draw-inflated 1X2 (`poisson_p_home/draw/away`)** — a draw-diagonal rescale of the Poisson
  score grid (default `0.95`, the post-2014 log-loss optimum), not recoverable from the
  lambdas. This is the model-stacking anchor.
- **Bayesian-shrunk form** (`shrunk_form_diff`, `matches_played_*`) — discounts noisy
  small-sample streaks.
- **Confederation** signals and **confederation-calibrated qualifying** log-ratios.

The deterministic Poisson post-processing (score-grid draw inflation, geometric-mean
lambda-ratio cap at 3.0x, knockout variance inflation x1.15, log-space lambda formula) runs
after the chronological feature pass.

### Squad market values (optional)

`mv_value_*` cannot be derived from the results CSV. Provide the `scrape_market_values.py`
output (`rank,country,confederation,market_value_raw,market_value_eur`) in `data/`; it is
name-normalized and log-transformed (`log1p` of EUR) to tame the heavy right skew while keeping
ordering and relative magnitude. Without it, the `mv_value_*` columns are neutral (NaN) and
TabPFN ignores them.

## Features

All features are built in a single chronological pass (`features.py`); each match only sees
matches that kicked off before it.

### Group A — strength

| Feature | Description |
|---|---|
| `home_fifa_points`, `away_fifa_points`, `fifa_points_diff` | FIFA ranking points (snapshot; 0 if team not in the FIFA CSV) and their difference |
| `attack_home/away`, `defense_home/away` | Poisson attack / defense multipliers (`exp` of the online log-space ratings) |
| `strength_diff` | Strength gap (`team_diff_home - team_diff_away`) |
| `mv_value_home/away/diff` | Log-transformed squad market value (`log1p` of EUR); NaN unless the market-values CSV is provided |
| `confederation_home/away` | Confederation code (0 = other, 1 UEFA … 6 OFC) |
| `confed_avg_points_home/away/diff` | Average FIFA ranking points of each team's confederation (snapshot) and their difference; NaN for unmapped (`other`) teams |

### Group B — match openness / randomness

| Feature | Description |
|---|---|
| `lambda_home`, `lambda_away`, `lambda_total` | Expected goals per side and total (openness proxy) |
| `poisson_p_home/draw/away` | Draw-inflated Poisson 1X2 (model-stacking anchor) |
| `is_neutral`, `is_knockout` | Neutral-venue and knockout flags (knockout defaults 0; set it on future bracket fixtures) |

### Group C — form, but shrunk

| Feature | Description |
|---|---|
| `home_form5`, `away_form5`, `form5_diff`, `form10_diff` | Points-per-game over last 5 / 10 |
| `home_gf5/ga5`, `away_gf5/ga5`, `gd10_diff` | Rolling goal stats |
| `matches_played_home/away` | Data-confidence signal |
| `shrunk_form_diff` | `form5_diff` shrunk toward 0 by sample size (`N/(N+10)`) |

### Groups D–F — momentum, head-to-head, qualifying

| Feature | Description |
|---|---|
| `home_streak`, `away_streak`, `home_rest`, `away_rest` | Win streak and days since last match (capped 90) |
| `h2h_n`, `h2h_home_winrate`, `h2h_draw_rate`, `h2h_gd` | Head-to-head record (from home team's perspective) |
| `qual_attack_diff`, `qual_defense_diff` | Confederation-calibrated qualifying log-ratio gaps |

## Credits & data sources

- Match history: [martj42/international_results](https://github.com/martj42/international_results)
- Strength: [FIFA/Coca-Cola World Ranking](https://www.fifa.com/en/world-rankings)
- Market values: [Transfermarkt](https://www.transfermarkt.com)
- Model + baseline: [TabPFN](https://github.com/PriorLabs/TabPFN) and the upstream
  [PriorLabs/tabpfn-football-predictions](https://github.com/PriorLabs/tabpfn-football-predictions)
  template, which this repository builds on.

Please respect each source's terms of use when scraping or redistributing data.

## License

See [LICENSE](LICENSE).
