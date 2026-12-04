#!/usr/bin/env python3
"""Undervisited Radar v2.1: spike-robust structural breakout forecaster.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from the input
file and writes {"ranked": [...]} with at most 10 eligible game ids
(visits < 25000) predicted to pass 100,000 visits within 30 days.

Method (tuned on the 12 public practice snapshots only):
  * Robust growth: log-linear slope of daily visits, winsorized at twice
    the median nonzero count so a single viral spike day cannot fake a
    trend. The slope is shrunk by history length (n / (n + 6)) and capped
    tighter for short histories (cap = 0.02 + 0.006 * n, max 0.12/day).
  * Recent level: median of the last 5 daily counts.
  * 30-day forecast S: geometric extrapolation of the recent level at the
    shrunk growth rate (flat 30 * r when growth is ~0, decaying
    geometric sum when growth is negative).
  * Score = (S / need) * (1 + 2 * favorites_ratio) * exp(14 * growth+)
    * sustain^1.5, where need = 100000 - visits and sustain =
    last_day / max(last 7 days) punishes one-day spikes that are already
    fading.
  * Week kind from the median last7/first7 daily-visits ratio over
    eligible games: < 0.95 -> nothing broke out (empty list);
    < 1.02 -> quiet (top 2); < 1.20 -> normal (top 4); else viral (top 10).

Stdlib only, no network, deterministic (ties broken by game id).
"""

import glob
import json
import math
import os
import sys

ELIGIBLE_MAX = 25000
TARGET = 100000
HORIZON = 30

# Tuned constants (practice snapshots).
SHRINK_K = 6.0
GROWTH_CAP_MAX = 0.12
GROWTH_CAP_MIN = -0.05
CAP_BASE = 0.02
CAP_PER_DAY = 0.006
WINSOR_MULT = 2.0
GROWTH_BONUS_EXP = 14.0
FAV_BONUS = 2.0
SUSTAIN_EXP = 1.5
T_EMPTY = 0.95
T_QUIET = 1.02
T_NORMAL = 1.20
LEN_QUIET = 2
LEN_NORMAL = 4
LEN_VIRAL = 10


def median(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(vals[mid])
    return 0.5 * (vals[mid - 1] + vals[mid])


def winsorized_slope(daily):
    """Log-linear slope of daily visits with spike winsorizing.

    Uses only nonzero days; each count is capped at WINSOR_MULT times the
    median nonzero count before taking logs, so one spike day cannot
    dominate the fitted trend.
    """
    nz = [(i, v) for i, v in enumerate(daily) if v > 0]
    n = len(nz)
    if n < 2:
        return 0.0, n
    med = median([v for _, v in nz])
    cap = WINSOR_MULT * med if med > 0 else float("inf")
    xs = [float(i) for i, _ in nz]
    ys = [math.log(min(v, cap)) for _, v in nz]
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0, n
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return slope, n


def forecast_30d(recent, growth):
    """Expected visits over the next 30 days from a daily rate growing
    (or shrinking) geometrically at `growth` per day."""
    if recent <= 0:
        return 0.0
    if abs(growth) < 1e-9:
        return HORIZON * recent
    if growth > 0:
        return recent * (math.exp(HORIZON * growth) - 1.0) / growth
    return recent * (1.0 - math.exp(HORIZON * growth)) / (-growth)


def score_game(game):
    daily = game.get("daily_visits") or []
    visits = game.get("visits", 0)
    slope, n = winsorized_slope(daily)
    # Shrink the growth estimate: short histories are noisy.
    growth = slope * (n / (n + SHRINK_K))
    # Cap growth tighter for short histories.
    cap = CAP_BASE + CAP_PER_DAY * n
    growth = max(GROWTH_CAP_MIN, min(min(GROWTH_CAP_MAX, cap), growth))
    recent = median(daily[-5:]) if daily else 0.0
    total = forecast_30d(recent, growth)
    need = TARGET - visits
    if need <= 0:
        return 0.0
    fav_ratio = game.get("favorites", 0) / visits if visits > 0 else 0.0
    quality = 1.0 + FAV_BONUS * fav_ratio
    bonus = math.exp(GROWTH_BONUS_EXP * growth) if growth > 0 else 1.0
    last7 = daily[-7:] if daily else []
    peak7 = max(last7) if last7 else 0
    last = daily[-1] if daily else 0
    sustain = (last / peak7) if peak7 > 0 else 1.0
    sustain = max(0.0, min(1.0, sustain))
    return (total / need) * quality * bonus * (sustain ** SUSTAIN_EXP)


def week_ratio(games):
    """Median last-7 / first-7 daily-visits ratio over eligible games."""
    ratios = []
    for g in games:
        if g.get("visits", 0) >= ELIGIBLE_MAX:
            continue
        daily = g.get("daily_visits") or []
        first = sum(daily[:7])
        last = sum(daily[-7:])
        if first > 0:
            ratios.append(last / first)
    if not ratios:
        return 1.0
    return median(ratios)


def rank_games(snapshot):
    games = [g for g in snapshot.get("games", [])
             if g.get("visits", 0) < ELIGIBLE_MAX]
    ratio = week_ratio(games)
    if ratio < T_EMPTY:
        return []
    if ratio < T_QUIET:
        limit = LEN_QUIET
    elif ratio < T_NORMAL:
        limit = LEN_NORMAL
    else:
        limit = LEN_VIRAL
    scored = [(score_game(g), g["id"]) for g in games]
    # Deterministic order: score desc, then id asc.
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _, gid in scored[:limit]]


def find_case():
    inputs = sorted(glob.glob("/input/*.in"))
    if inputs:
        path = inputs[0]
        case = os.path.splitext(os.path.basename(path))[0]
        return path, os.path.join("/output", case + ".out")
    return None, None


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    elif len(argv) == 2:
        in_path = argv[1]
        case = os.path.splitext(os.path.basename(in_path))[0]
        out_path = os.path.join("/output", case + ".out")
    else:
        in_path, out_path = find_case()
        if in_path is None:
            sys.stderr.write("no input snapshot found\n")
            return 1
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_games(snapshot)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}))
        fh.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
