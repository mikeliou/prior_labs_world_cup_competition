"""Predict international football fixtures with TabPFN on engineered match features.

FIFA-ranking + form baseline, plus a match-randomness layer (match openness via an
online Poisson attack/defense rating, draw-inflated 1X2, Bayesian-shrunk form,
confederation-calibrated qualifying signal).
"""
import argparse
import csv
import glob
import logging
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss
from tabpfn_client import TabPFNClassifier, set_access_token

from features import FEATURES, build_features

logging.basicConfig(format="[%(levelname)s] %(asctime)s - %(message)s", level=logging.INFO)
logger = logging.getLogger("predict")

TODAY = pd.Timestamp.now().normalize()
TRAIN_START = pd.Timestamp(os.getenv("TRAIN_START", "2014-01-01"))
MAX_TRAIN = int(os.getenv("MAX_TRAIN", "10000"))
DATA = os.getenv("RESULTS_CSV", "data/results.csv")
MARKET_VALUES_CSV = os.getenv("MARKET_VALUES_CSV", "data/national_team_market_values.csv")
FIFA_WORLD_RANKING_CSV = os.getenv("FIFA_WORLD_RANKING_CSV", "data/fifa_world_ranking.csv")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "outputs")
RAW_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"


def authenticate() -> None:
    """Set the TabPFN token from TABPFN_API_KEY, else defer to interactive login.

    tabpfn-client prompts for a browser login on first use when no token is set,
    which blocks non-interactive runs (CI, cron); exporting TABPFN_API_KEY skips it.
    """
    token = os.getenv("TABPFN_API_KEY")
    if token:
        set_access_token(token)
        logger.info(">>> Authenticated with TabPFN via TABPFN_API_KEY.")
    else:
        logger.info(">>> TABPFN_API_KEY not set; tabpfn-client will use interactive login.")

# The FIFA ranking and Transfermarkt snapshots name countries differently from the
# martj42 results dataset. Normalize snapshot names to the results naming (and to the
# confederations.py keys) so the fifa_points / mv_value features are dense rather than 0.
TEAM_ALIASES = {
    "USA": "United States",
    "IR Iran": "Iran",
    "Türkiye": "Turkey",
    "Turkiye": "Turkey",
    "Côte d'Ivoire": "Ivory Coast",
    "Korea Republic": "South Korea",
    "Czechia": "Czech Republic",
    "Congo DR": "DR Congo",
    "Democratic Republic of the Congo": "DR Congo",
    "Republic of the Congo": "Congo",
    "Cabo Verde": "Cape Verde",
    "China PR": "China",
    "Kyrgyz Republic": "Kyrgyzstan",
    "The Gambia": "Gambia",
    "DPR Korea": "North Korea",
    "St. Kitts and Nevis": "Saint Kitts and Nevis",
    "St. Lucia": "Saint Lucia",
    "St. Vincent / Grenadines": "Saint Vincent and the Grenadines",
    "Chinese Taipei": "Taiwan",
    "US Virgin Islands": "United States Virgin Islands",
    "Bosnia-Herzegovina": "Bosnia and Herzegovina",
    "Brunei Darussalam": "Brunei",
    "Saint-Martin": "Saint Martin",
}


def _resolve_snapshot_path(path: str, glob_pattern: str) -> str | None:
    """Return `path` if it exists, else the most recent file matching `glob_pattern`.

    Snapshot files are written with a date suffix (e.g. fifa_world_ranking_20260628.csv),
    so the stable default rarely exists; fall back to the latest dated file in the same dir.
    """
    if os.path.exists(path):
        return path
    candidates = sorted(glob.glob(os.path.join(os.path.dirname(path) or ".", glob_pattern)))
    return candidates[-1] if candidates else None


def _canonical_team(name: str) -> str:
    """Map a snapshot country name to its martj42 results-dataset equivalent."""
    return TEAM_ALIASES.get(name, name)


def load_data(refresh: bool = False) -> pd.DataFrame:
    """Load and lightly clean the results CSV, downloading it if missing or refresh=True."""
    if refresh or not os.path.exists(DATA):
        logger.info(">>> Downloading dataset from source...")
        if os.path.dirname(DATA):
            os.makedirs(os.path.dirname(DATA), exist_ok=True)
        pd.read_csv(RAW_URL).to_csv(DATA, index=False)
    df = pd.read_csv(DATA)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["neutral"] = df["neutral"].astype(str).str.upper().eq("TRUE").astype(int)
    df["home_score"] = pd.to_numeric(df["home_score"], errors="coerce")
    df["away_score"] = pd.to_numeric(df["away_score"], errors="coerce")
    df["outcome"] = np.select(
        [df["home_score"] > df["away_score"], df["home_score"] < df["away_score"]],
        ["home_win", "away_win"], default="draw")
    df.loc[df["home_score"].isna(), "outcome"] = np.nan
    if "is_knockout" not in df.columns:
        df["is_knockout"] = 0
    return df


def load_market_values(path: str) -> dict[str, float] | None:
    """Load squad market values as log-transformed EUR amounts (team -> log1p(eur)).

    Expects the scrape_market_values.py output: a CSV with a team-name column
    ('country' or 'team') and 'market_value_eur'. Country names are normalized to the
    results-dataset naming. The raw EUR values are heavily right-skewed, so they are
    log-transformed to keep full ordering and relative magnitude without letting the
    superpowers dominate. If `path` is absent, falls back to the most recent
    'national_team_market_values_*.csv' in the same directory; returns None if none exist.
    """
    resolved = _resolve_snapshot_path(path, "national_team_market_values_*.csv")
    if resolved is None:
        logger.info(">>> No market-value file at %s; mv_value_* will be neutral (NaN).", path)
        return None
    mv = pd.read_csv(resolved)
    team_col = "team" if "team" in mv.columns else "country"
    if team_col not in mv.columns or "market_value_eur" not in mv.columns:
        raise ValueError(
            f"{resolved} must contain a team column ('team' or 'country') and "
            f"'market_value_eur', got {list(mv.columns)}")
    mv = mv.dropna(subset=["market_value_eur"]).copy()
    mv["team"] = mv[team_col].map(_canonical_team)
    log_values = np.log1p(mv["market_value_eur"].astype(float))
    logger.info(">>> Loaded market values for %d teams from %s.", len(mv), resolved)
    return dict(zip(mv["team"], log_values))


def load_fifa_points(path: str) -> dict[str, float] | None:
    """Load the FIFA ranking snapshot (team -> points). Returns None if absent.

    Expects the scrape_fifa_ranking.py output: a CSV with a team-name column ('country'
    or 'team') and a points column ('points' or 'fifa_points'). Country names are
    normalized to the results-dataset naming; teams outside the snapshot get 0 in the
    feature table. If `path` is absent, falls back to the most recent
    'fifa_world_ranking_*.csv' in the same directory.
    """
    resolved = _resolve_snapshot_path(path, "fifa_world_ranking_*.csv")
    if resolved is None:
        logger.warning(
            ">>> No FIFA ranking file at %s; fifa_points_* will be 0 for every team. "
            "Drop a CSV with columns 'country,points' to enable the signal.", path)
        return None
    fifa = pd.read_csv(resolved)
    team_col = "team" if "team" in fifa.columns else "country"
    points_col = "fifa_points" if "fifa_points" in fifa.columns else "points"
    if team_col not in fifa.columns or points_col not in fifa.columns:
        raise ValueError(
            f"{resolved} must contain a team column ('team' or 'country') and a points "
            f"column ('points' or 'fifa_points'), got {list(fifa.columns)}")
    teams = fifa[team_col].map(_canonical_team)
    logger.info(">>> Loaded FIFA ranking points for %d teams from %s.", len(fifa), resolved)
    return dict(zip(teams, fifa[points_col].astype(float)))


def load_confederation_avg_points(path: str) -> dict[str, float] | None:
    """Average FIFA ranking points per confederation, from the world-ranking snapshot.

    Expects the scrape_fifa_ranking.py output: a CSV with columns 'confederation' and
    'points'. If `path` is absent, falls back to the most recent
    'fifa_world_ranking_*.csv' in the same directory. Returns None when no file is found,
    in which case confed_avg_points_* stay neutral (NaN).
    """
    resolved = _resolve_snapshot_path(path, "fifa_world_ranking_*.csv")
    if resolved is None:
        logger.warning(
            ">>> No FIFA world-ranking file at %s; confed_avg_points_* will be NaN. "
            "Drop a CSV with columns 'confederation,points' to enable the signal.", path)
        return None
    ranking = pd.read_csv(resolved)
    if not {"confederation", "points"}.issubset(ranking.columns):
        raise ValueError(
            f"{resolved} must contain columns 'confederation' and 'points', "
            f"got {list(ranking.columns)}")
    avg = ranking.groupby("confederation")["points"].mean()
    logger.info(">>> Confederation average points from %s: %s", resolved,
                {k: round(v, 1) for k, v in avg.items()})
    return avg.to_dict()


ID_COLS = ["date", "home_team", "away_team", "tournament", "neutral", "is_knockout", "outcome"]


def dump_feature_matrix(matrix: pd.DataFrame, label: str) -> str:
    """Write the exact feature matrix fed to the model (plus id columns) to CSV for debugging."""
    cols = [c for c in ID_COLS if c in matrix.columns] + FEATURES
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, f"feature_matrix_{label}_{pd.Timestamp.now():%Y%m%d}.csv")
    matrix[cols].to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)
    logger.info(">>> Wrote %d x %d feature matrix -> %s", len(matrix), len(FEATURES), path)
    return path


def train(pool: pd.DataFrame) -> TabPFNClassifier:
    """Fit TabPFN on the feature matrix; ignore_pretraining_limits allows >1000 rows."""
    clf = TabPFNClassifier(ignore_pretraining_limits=True, random_state=42)
    clf.fit(pool[FEATURES].values, pool["outcome"].values)
    return clf


def main():
    """Backtest on the previous calendar month, then predict all upcoming fixtures."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="Re-download dataset from source")
    args = parser.parse_args()

    authenticate()
    df = load_data(refresh=args.refresh)
    latest_date = df[df["date"].notna()]["date"].max()
    logger.info("Latest game in dataset: %s (freshness: %s)",
                latest_date.date(), pd.Timestamp.now() - latest_date)

    mv_values = load_market_values(MARKET_VALUES_CSV)
    fifa_pts = load_fifa_points(FIFA_WORLD_RANKING_CSV)
    confed_avg_pts = load_confederation_avg_points(FIFA_WORLD_RANKING_CSV)
    logger.info(">>> Building features (%d matches)...", len(df))
    feats = build_features(df, market_values=mv_values, fifa_points=fifa_pts,
                           confed_avg_points=confed_avg_pts)

    played = feats[feats["outcome"].notna() & (feats["date"] >= TRAIN_START)]
    future = feats[feats["home_score"].isna() & (feats["date"] > TODAY)].sort_values("date")

    month = TODAY.to_period("M") - 1
    test = played[(played["date"] >= month.start_time) & (played["date"] < (month + 1).start_time)]
    if len(test):
        logger.info(">>> Backtesting on %s (%d matches)...", month, len(test))
        dump_feature_matrix(test, "backtest")
        clf = train(played[played["date"] < month.start_time].tail(MAX_TRAIN))
        proba = clf.predict_proba(test[FEATURES].values)
        pred = clf.classes_[proba.argmax(1)]
        logger.info("Backtest %s: accuracy %.0f%%, log-loss %.3f",
                    month, 100 * accuracy_score(test["outcome"], pred),
                    log_loss(test["outcome"], proba, labels=clf.classes_))

    if not len(future):
        logger.info("No upcoming fixtures found in dataset; nothing to predict.")
        return

    logger.info(">>> Training final model and predicting %d fixtures...", len(future))
    dump_feature_matrix(future, "fixtures")
    clf = train(played.tail(MAX_TRAIN))
    proba = clf.predict_proba(future[FEATURES].values)
    cols = {c: proba[:, i] for i, c in enumerate(clf.classes_)}

    out = future[["date", "home_team", "away_team"]].copy()
    out["predicted"] = clf.classes_[proba.argmax(1)]
    out["p_home_win"] = cols["home_win"]
    out["p_draw"] = cols["draw"]
    out["p_away_win"] = cols["away_win"]

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    filename = os.path.join(OUTPUT_DIR, f"predictions_{pd.Timestamp.now():%Y%m%d}.csv")
    out.to_csv(filename, index=False, quoting=csv.QUOTE_MINIMAL)
    logger.info("%d fixture predictions -> %s", len(out), filename)
    for r in out.itertuples():
        print(f"  {r.date.date()}  {r.home_team:>20} vs {r.away_team:<20}  "
              f"-> {r.predicted:<9}  H {r.p_home_win:4.0%} | D {r.p_draw:4.0%} | A {r.p_away_win:4.0%}")


if __name__ == "__main__":
    main()
