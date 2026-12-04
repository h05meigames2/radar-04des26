#!/usr/bin/env python3
"""Undervisited Radar: Rank the Next Roblox Breakout (v2).

Reads one snapshot (/input/<id>.in) and writes a ranked shortlist of at most
10 eligible games (< 25,000 visits) predicted to pass 100,000 visits within
30 days, to /output/<id>.out. Stdlib only, deterministic, no network.

Method (fitted offline on the 12 public practice snapshots):
  1. Per game, estimate its current daily level and daily growth multiplier
     from a log-linear fit over its nonzero daily counts. Growth is shrunk
     toward 1 by history length (short histories are noisy) and capped
     tighter the shorter the history, so brand-new launches cannot claim
     explosive growth from two or three rising days.
  2. A linear model predicts log(30-day visits) from level, growth, need,
     favorites share, session length, age, history length, spike ratio and
     growth interactions. The score is a lower-confidence-bound projection:
     predicted visits discounted by the residual spread of games with the
     same history length, divided by the visits still needed, times a
     growth bonus. Short-history games are therefore only picked when
     their evidence is strong.
  3. The week's kind is read off the platform itself: the median
     last-7-days / first-7-days daily-visits ratio over eligible games.
     Quiet weeks get a very short list (2-4 breakouts exist, and the DCG
     denominator is max(list length, breakout count), so a third pick
     that is not a breakout can only hurt when just 2 broke out),
     normal weeks a medium list, viral weeks the full 10, and a falling
     platform (no-breakout week) gets an empty list. A lone eligible
     game is always listed.
"""

import json
import math
import os
import sys

# --- Fitted model: OLS on log(30-day visits + 1), all 12 practice snapshots.
# Feature order: loglvl, logg, logneed, fav, sess, logage, nnz, spike,
#                logm7, gfav, gsess
_MU = [4.724946437114001, 0.011998843200306503, 11.446982157075968,
       0.052467210006016916, 13.898709677419369, 3.5727746340272803,
       11.931612903225806, 2.4275707066580647, 4.647747949940247,
       0.006431775682934179, 0.017976221971803374]
_SD = [1.534481788765775, 0.059244672831761366, 0.07147674885333805,
       0.029846974926636672, 7.748135707201991, 1.5817431155028097,
       4.0277599340967605, 2.5125071005356556, 1.4910999587763296,
       0.03497832740781318, 0.09441040283352152]
_W = [1.7226057833758863, 0.3463655171349094, -0.018012067637211762,
      0.05178950944732163, 0.057447076985728956, -0.18933292320594464,
      0.16962699692159033, -0.57730822074199, -0.23848756159669088,
      0.14877867455879829, 0.0038842109434615614]
_B0 = 8.00946972607482

_ALPHA = 12.0   # growth bonus exponent on the shrunk growth multiplier
_LCB = 2.0      # lower-confidence-bound discount, in residual std devs

# Residual std of log(30-day visits) by number of nonzero days in the
# 14-day window (measured on the practice snapshots).
def _sigma(nnz):
    if nnz <= 3:
        return 0.92
    if nnz <= 6:
        return 0.82
    if nnz <= 10:
        return 0.66
    return 0.60


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def _linfit(xs, ys):
    """Least-squares slope/intercept of ys on xs (plain Python)."""
    n = len(xs)
    sx = sum(xs)
    sy = sum(ys)
    sxx = sum(x * x for x in xs)
    sxy = sum(x * y for x, y in zip(xs, ys))
    den = n * sxx - sx * sx
    if den == 0:
        return 0.0, (sy / n if n else 0.0)
    slope = (n * sxy - sx * sy) / den
    return slope, (sy - slope * sx) / n


def _features(g):
    d = [float(x) for x in g["daily_visits"]]
    n = len(d)
    v = g["visits"]
    need = max(100000 - v, 1)
    nz_idx = [i for i, x in enumerate(d) if x > 0]
    nz = [d[i] for i in nz_idx]
    nnz = len(nz)
    med = _median(nz) if nz else 0.0

    if nnz >= 3:
        slope, inter = _linfit([float(i) for i in nz_idx],
                               [math.log(x) for x in nz])
        lvl_fit = math.exp(inter + slope * (n - 1))
    elif nnz >= 1:
        slope = 0.0
        lvl_fit = d[nz_idx[-1]]
    else:
        slope = 0.0
        lvl_fit = 0.0

    # Shrink growth toward 1 by history length, then cap it tighter for
    # short histories (a 2-day rise is not evidence of 35%/day growth).
    shrink = nnz / (nnz + 4.0)
    geff = 1.0 + (math.exp(slope) - 1.0) * shrink
    cap = 1.05 + 0.13 * min(1.0, nnz / 10.0)
    geff = min(max(geff, 0.90), cap)

    if nnz >= 7:
        lvl = lvl_fit
    elif nnz >= 1:
        lvl = 0.5 * lvl_fit + 0.5 * med
    else:
        lvl = 0.0

    spike = min((max(d) / med) if med > 0 else 0.0, 10.0)
    last7 = d[-7:]
    m7 = _median([x for x in last7 if x > 0])

    fav = (g["favorites"] / v) if v > 0 else 0.0
    sess = float(g["avg_session_min"])
    logg = math.log(geff)
    return {
        "loglvl": math.log(lvl + 1.0),
        "logg": logg,
        "logneed": math.log(need),
        "fav": fav,
        "sess": sess,
        "logage": math.log(max(g["days_since_release"], 1)),
        "nnz": float(nnz),
        "spike": spike,
        "logm7": math.log(m7 + 1.0),
        "gfav": logg * fav * 10.0,
        "gsess": logg * sess / 10.0,
        "geff": geff,
        "need": need,
    }


def _score(f):
    x = [f["loglvl"], f["logg"], f["logneed"], f["fav"], f["sess"],
         f["logage"], f["nnz"], f["spike"], f["logm7"], f["gfav"],
         f["gsess"]]
    logpred = _B0
    for xi, mu, sd, w in zip(x, _MU, _SD, _W):
        logpred += w * (xi - mu) / sd
    nnz = int(f["nnz"])
    return (math.exp(logpred - _LCB * _sigma(nnz)) / f["need"]
            * (f["geff"] ** _ALPHA))


def _week_kind(games):
    """Median last-7 / first-7 daily-visits ratio over eligible games."""
    ratios = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        d = g["daily_visits"]
        first = sum(d[:7])
        last = sum(d[-7:])
        if first > 0:
            ratios.append(last / first)
    if not ratios:
        return "quiet"
    mg = _median(ratios)
    if mg < 0.95:
        return "none"
    if mg < 1.02:
        return "quiet"
    if mg < 1.20:
        return "normal"
    return "viral"


_LIST_LEN = {"none": 0, "quiet": 2, "normal": 5, "viral": 10}


def rank(snapshot):
    games = snapshot.get("games", [])
    eligible = [g for g in games if g["visits"] < 25000]
    if not eligible:
        return []
    if len(eligible) == 1:
        return [eligible[0]["id"]]
    scored = []
    for g in eligible:
        f = _features(g)
        scored.append((_score(f), g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    limit = _LIST_LEN[_week_kind(games)]
    return [gid for _, gid in scored[:limit]]


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    elif len(argv) == 2:
        in_path = argv[1]
        out_path = None
    else:
        in_dir = "/input"
        names = sorted(fn for fn in os.listdir(in_dir)
                       if fn.endswith(".in"))
        if not names:
            return 1
        in_path = os.path.join(in_dir, names[0])
        out_path = None
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = rank(snapshot)
    if out_path is None:
        base = os.path.basename(in_path)
        case_id = base[:-3] if base.endswith(".in") else base
        out_path = os.path.join("/output", case_id + ".out")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": picks}, fh)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
