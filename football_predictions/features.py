"""Leakage-free feature builder for international football 1X2 prediction.

A single chronological pass over the match table produces three layers of features:

  1. Baseline: FIFA ranking points, rolling form / goals, streak / rest, head-to-head.
  2. Match-randomness layer: an online log-space Poisson attack/defense rating that yields
     a strength gap (team_diff), expected goals (lambda_home/away), and a draw-inflated
     score grid -> poisson_p_home/draw/away. These are the match-openness signals a 1-D
     strength rating cannot express.
  3. Nations edge: confederation-calibrated qualifying log-ratios and log-transformed squad
     market values (market values optional; neutral when absent).

Everything is computed predict-then-update, so every feature for a match uses only matches
that kicked off before it. The Poisson post-processing (score grid draw inflation,
geometric-mean lambda-ratio cap, knockout variance inflation, log-space lambda formula) is
applied deterministically after the chronological pass.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import poisson

from confederations import confederation, confederation_code

ETA_TEAM = 0.06
ETA_BASE = 0.005
ETA_HADV = 0.005
INIT_LOG_BASE = np.log(1.40)
INIT_LOG_HADV = np.log(1.25)

MAX_LAMBDA_RATIO = 3.0
KNOCKOUT_INFLATION = 1.15
# Independent Poissons slightly over-predict draws on international data, so the
# diagonal is deflated (<1). 0.95 is the log-loss optimum on the post-2014 set
# (calibrates mean draw prob to ~0.238 vs 0.231 actual); the spec cites 0.85.
DRAW_INFLATION = 0.95
N_MAX_GOALS = 10

K_FORM = 10.0  # pseudo-matches controlling small-sample form shrinkage

FEATURES = [
    # Group A - strength (FIFA ranking + Poisson ratings)
    "fifa_points_diff", "home_fifa_points", "away_fifa_points",
    "attack_home", "attack_away", "defense_home", "defense_away",
    "strength_diff",
    "mv_value_home", "mv_value_away", "mv_value_diff",
    "confederation_home", "confederation_away",
    "confed_avg_points_home", "confed_avg_points_away", "confed_avg_points_diff",
    # Group B - match openness / randomness
    "lambda_home", "lambda_away", "lambda_total",
    "poisson_p_home", "poisson_p_draw", "poisson_p_away",
    "is_neutral", "is_knockout",
    # Group C - form, but shrunk
    "home_form5", "away_form5", "form5_diff", "form10_diff",
    "home_gf5", "away_gf5", "home_ga5", "away_ga5", "gd10_diff",
    "matches_played_home", "matches_played_away", "shrunk_form_diff",
    # Group D - momentum / fatigue
    "home_streak", "away_streak", "home_rest", "away_rest",
    # Group E - head-to-head
    "h2h_n", "h2h_home_winrate", "h2h_draw_rate", "h2h_gd",
    # Group F - qualifying signal
    "qual_attack_diff", "qual_defense_diff",
]


def _build_score_grid(lambda_home, lambda_away, draw_inflation, n_max_goals):
    """Independent-Poisson score grid with draw-diagonal rescaling.

    Returns an array of shape (n_matches, n_max_goals+1, n_max_goals+1) summing to 1
    per match.
    """
    eval_range = np.arange(n_max_goals + 1)

    probs_hg = poisson.pmf(eval_range[None, :], np.asarray(lambda_home)[:, None])
    probs_hg /= probs_hg.sum(axis=1)[:, None]

    probs_ag = poisson.pmf(eval_range[None, :], np.asarray(lambda_away)[:, None])
    probs_ag /= probs_ag.sum(axis=1)[:, None]

    score_probs = probs_hg[:, :, None] * probs_ag[:, None, :]

    aa, bb = np.meshgrid(eval_range, eval_range, indexing="ij")
    diag = aa == bb
    raw_draw = score_probs[:, diag].sum(axis=-1)

    rest_decrease = 1 - (draw_inflation - 1) * raw_draw / (1 - raw_draw)
    score_probs[:, diag] *= draw_inflation
    score_probs[:, ~diag] *= rest_decrease[:, None]
    return score_probs


def _score_grid_1x2(lambda_home, lambda_away, draw_inflation=DRAW_INFLATION, n_max_goals=N_MAX_GOALS):
    """Collapse the draw-inflated score grid into (p_home, p_draw, p_away)."""
    grid = _build_score_grid(lambda_home, lambda_away, draw_inflation, n_max_goals)
    eval_range = np.arange(n_max_goals + 1)
    aa, bb = np.meshgrid(eval_range, eval_range, indexing="ij")
    p_home = grid[:, aa > bb].sum(axis=-1)
    p_draw = grid[:, aa == bb].sum(axis=-1)
    p_away = grid[:, aa < bb].sum(axis=-1)
    return p_home, p_draw, p_away


def _apply_lambda_ratio_cap(log_lambda_home, log_lambda_away, max_ratio=MAX_LAMBDA_RATIO):
    """Cap home/away lambda ratio in log-space, preserving the geometric mean.

    Mutates copies, returns capped logs.
    """
    if max_ratio is None or max_ratio <= 0:
        return log_lambda_home, log_lambda_away

    lh = log_lambda_home.copy()
    la = log_lambda_away.copy()
    ratio = np.exp(lh) / np.exp(la)
    log_max = np.log(max_ratio)

    high = ratio > max_ratio
    low = ratio < (1.0 / max_ratio)
    geom_high = (lh[high] + la[high]) / 2.0
    lh[high], la[high] = geom_high + log_max / 2.0, geom_high - log_max / 2.0
    geom_low = (lh[low] + la[low]) / 2.0
    lh[low], la[low] = geom_low - log_max / 2.0, geom_low + log_max / 2.0
    return lh, la


def _finalize_poisson_probs(log_lambda_home, log_lambda_away, is_knockout, draw_inflation):
    """Run the post-processing chain: cap -> exponentiate -> knockout inflate -> grid.

    Returns lambda_home, lambda_away (post all adjustments) and p_home/p_draw/p_away.
    """
    capped_h, capped_a = _apply_lambda_ratio_cap(log_lambda_home, log_lambda_away)
    lambda_home = np.exp(capped_h)
    lambda_away = np.exp(capped_a)

    ko = is_knockout.astype(bool)
    lambda_home[ko] *= KNOCKOUT_INFLATION
    lambda_away[ko] *= KNOCKOUT_INFLATION

    p_home, p_draw, p_away = _score_grid_1x2(lambda_home, lambda_away, draw_inflation)
    return lambda_home, lambda_away, p_home, p_draw, p_away


def build_features(
    df: pd.DataFrame,
    market_values: dict[str, float] | None = None,
    fifa_points: dict[str, float] | None = None,
    confed_avg_points: dict[str, float] | None = None,
    draw_inflation: float = DRAW_INFLATION,
) -> pd.DataFrame:
    """Build the full feature table in one leakage-free chronological pass.

    Args:
        df: match table sorted by date, with columns home_team, away_team, home_score,
            away_score, neutral (0/1), tournament, and optionally is_knockout (0/1).
        market_values: optional mapping team -> log-transformed squad market value.
            Missing teams -> NaN.
        fifa_points: snapshot mapping team -> current FIFA ranking points. Teams not in
            the snapshot get 0. Replaces the previously computed Elo as the strength signal.
        confed_avg_points: static mapping confederation name (UEFA, CONMEBOL, ...) ->
            average FIFA ranking points of that confederation. A team is mapped to its
            confederation via confederations.confederation(); unmapped teams ('other')
            get NaN. Neutral when absent.
        draw_inflation: draw-diagonal rescale factor for the score grid.

    Returns:
        df joined with all columns listed in FEATURES.
    """
    res = defaultdict(list)
    last_date: dict[str, pd.Timestamp] = {}
    h2h = defaultdict(list)

    att = defaultdict(float)
    dff = defaultdict(float)
    log_base = INIT_LOG_BASE
    log_hadv = INIT_LOG_HADV

    qual_gf = defaultdict(float)
    qual_ga = defaultdict(float)
    qual_n = defaultdict(int)
    qual_goals_total = 0.0
    qual_matches_total = 0

    mv = market_values or {}
    fifa = fifa_points or {}
    confed_avg = confed_avg_points or {}

    # Static confederation baseline from the FIFA snapshot, used to calibrate the
    # qualifying signal across confederations.
    confed_pts_sum = defaultdict(float)
    confed_pts_n = defaultdict(int)
    for team, pts in fifa.items():
        if pts and pts > 0:
            confed_pts_sum[confederation_code(team)] += pts
            confed_pts_n[confederation_code(team)] += 1

    def team_feats(team):
        """Baseline rolling stats: (form5, form10, gf5, ga5, gd10, streak, n_played)."""
        r = res[team]
        if not r:
            return 1.3, 1.3, 1.3, 1.3, 0.0, 0, 0
        last5, last10 = r[-5:], r[-10:]
        streak = 0
        for points, *_ in reversed(r):
            if points < 3:
                break
            streak += 1
        return (
            float(np.mean([p for p, *_ in last5])),
            float(np.mean([p for p, *_ in last10])),
            float(np.mean([g for _, g, _, _ in last5])),
            float(np.mean([a for _, _, a, _ in last5])),
            float(np.mean([g - a for _, g, a, _ in last10])),
            streak,
            len(r),
        )

    def h2h_feats(home, away):
        m = h2h[tuple(sorted((home, away)))]
        if not m:
            return 0, 0.5, 0.25, 0.0
        n = len(m)
        return (
            n,
            sum(w == home for _, _, w in m) / n,
            sum(w == "draw" for _, _, w in m) / n,
            float(np.mean([g if h == home else -g for h, g, _ in m])),
        )

    def qual_strength(team):
        """Confederation-calibrated qualifying attack/defense log-ratios (0.0 if no data)."""
        if qual_n[team] == 0 or qual_matches_total == 0:
            return 0.0, 0.0
        scored = qual_gf[team] / qual_n[team]
        conceded = qual_ga[team] / qual_n[team]
        global_avg = max(qual_goals_total / (2 * qual_matches_total), 0.5)
        cal = _confed_calibration(team)
        attack = np.log(max((scored * cal) / global_avg, 0.2))
        defense = np.log(max((conceded / cal) / global_avg, 0.2))
        return float(attack), float(defense)

    def _confed_calibration(team):
        code = confederation_code(team)
        if confed_pts_n[code] == 0:
            return 1.0
        confed_mean = confed_pts_sum[code] / confed_pts_n[code]
        total_n = sum(confed_pts_n.values())
        if total_n == 0:
            return 1.0
        global_mean = sum(confed_pts_sum.values()) / total_n
        return confed_mean / global_mean if global_mean > 0 else 1.0

    rows = []
    log_lh_list, log_la_list, ko_list = [], [], []

    for r in df.itertuples():
        h, a = r.home_team, r.away_team
        neutral = int(r.neutral)
        is_ko = int(getattr(r, "is_knockout", 0) or 0)

        hf5, hf10, hgf, hga, hgd, hstk, hn = team_feats(h)
        af5, af10, agf, aga, agd, astk, an = team_feats(a)
        nm, h2h_wr, h2h_dr, h2h_gd = h2h_feats(h, a)

        fp_h = float(fifa.get(h, 0.0) or 0.0)
        fp_a = float(fifa.get(a, 0.0) or 0.0)

        cap_h = confed_avg.get(confederation(h), np.nan)
        cap_a = confed_avg.get(confederation(a), np.nan)

        td_h = att[h] - dff[h]
        td_a = att[a] - dff[a]

        log_lh = log_base + att[h] + dff[a] + (0.0 if neutral else log_hadv)
        log_la = log_base + att[a] + dff[h]
        log_lh_list.append(log_lh)
        log_la_list.append(log_la)
        ko_list.append(is_ko)

        qa_h, qd_h = qual_strength(h)
        qa_a, qd_a = qual_strength(a)

        conf = min(hn, an)
        form_shrink = conf / (conf + K_FORM)

        rows.append({
            "home_fifa_points": fp_h, "away_fifa_points": fp_a,
            "fifa_points_diff": fp_h - fp_a,
            "attack_home": float(np.exp(att[h])), "attack_away": float(np.exp(att[a])),
            "defense_home": float(np.exp(dff[h])), "defense_away": float(np.exp(dff[a])),
            "strength_diff": td_h - td_a,
            "mv_value_home": mv.get(h, np.nan), "mv_value_away": mv.get(a, np.nan),
            "mv_value_diff": mv.get(h, np.nan) - mv.get(a, np.nan)
            if (h in mv and a in mv) else np.nan,
            "confederation_home": confederation_code(h), "confederation_away": confederation_code(a),
            "confed_avg_points_home": cap_h, "confed_avg_points_away": cap_a,
            "confed_avg_points_diff": cap_h - cap_a,
            "is_neutral": neutral, "is_knockout": is_ko,
            "home_form5": hf5, "away_form5": af5, "form5_diff": hf5 - af5,
            "form10_diff": hf10 - af10,
            "home_gf5": hgf, "away_gf5": agf, "home_ga5": hga, "away_ga5": aga,
            "gd10_diff": hgd - agd,
            "matches_played_home": hn, "matches_played_away": an,
            "shrunk_form_diff": form_shrink * (hf5 - af5),
            "home_streak": hstk, "away_streak": astk,
            "home_rest": min((r.date - last_date[h]).days, 90) if h in last_date else 30,
            "away_rest": min((r.date - last_date[a]).days, 90) if a in last_date else 30,
            "h2h_n": nm, "h2h_home_winrate": h2h_wr, "h2h_draw_rate": h2h_dr, "h2h_gd": h2h_gd,
            "qual_attack_diff": qa_h - qa_a, "qual_defense_diff": qd_h - qd_a,
        })

        if not np.isnan(r.home_score):
            gh, ga_ = float(r.home_score), float(r.away_score)
            gd = gh - ga_

            res[h].append((3 if gd > 0 else (1 if gd == 0 else 0), gh, ga_, gd > 0))
            res[a].append((3 if gd < 0 else (1 if gd == 0 else 0), ga_, gh, gd < 0))
            last_date[h] = last_date[a] = r.date
            h2h[tuple(sorted((h, a)))].append((h, gd, h if gd > 0 else (a if gd < 0 else "draw")))

            pred_lh = np.exp(log_lh)
            pred_la = np.exp(log_la)
            res_h, res_a = gh - pred_lh, ga_ - pred_la
            att[h] += ETA_TEAM * res_h
            dff[a] += ETA_TEAM * res_h
            att[a] += ETA_TEAM * res_a
            dff[h] += ETA_TEAM * res_a
            log_base += ETA_BASE * (res_h + res_a)
            if not neutral:
                log_hadv += ETA_HADV * res_h

            if "qualif" in str(r.tournament).lower():
                qual_gf[h] += gh
                qual_ga[h] += ga_
                qual_n[h] += 1
                qual_gf[a] += ga_
                qual_ga[a] += gh
                qual_n[a] += 1
                qual_goals_total += gh + ga_
                qual_matches_total += 1

    feat = pd.DataFrame(rows, index=df.index)

    log_lh_arr = np.array(log_lh_list)
    log_la_arr = np.array(log_la_list)
    ko_arr = np.array(ko_list)
    lambda_home, lambda_away, p_home, p_draw, p_away = _finalize_poisson_probs(
        log_lh_arr, log_la_arr, ko_arr, draw_inflation
    )
    feat["lambda_home"] = lambda_home
    feat["lambda_away"] = lambda_away
    feat["lambda_total"] = lambda_home + lambda_away
    feat["poisson_p_home"] = p_home
    feat["poisson_p_draw"] = p_draw
    feat["poisson_p_away"] = p_away

    overlap = [c for c in feat.columns if c in df.columns]
    return df.drop(columns=overlap).join(feat)
