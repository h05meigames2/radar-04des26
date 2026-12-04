# SPDX-License-Identifier: MIT
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot ({"snapshot_date", "games": [...]}) from /input/<id>.in
(or $MAKEFUN_INPUT_DIR / a path given on the command line) and writes a
ranked shortlist of at most 10 eligible game ids (visits < 25,000) to
/output/<id>.out (or $MAKEFUN_OUTPUT_DIR).

Method (fitted on the 12 public practice snapshots, leave-one-case-out
validated): a two-stage forecaster.

1. Candidate pool: games whose recent daily level sits in the band where
   breakouts actually happen (mean of the last 3 days between 100 and
   1,500 visits/day, with a non-negative, non-spiky 7-day log slope), plus
   brand-new launches (4 or fewer non-zero days). Games already at
   1,500+ visits/day never broke out in practice; flat games and one-day
   spikes that fade almost never do either.
2. A logistic model scores every pool game on: recent level (log and
   squared), 7-day log growth (and squared), new-launch flags, favourite
   share, session length, recent level vs the daily visits still needed to
   reach 100,000, spike ratio, age, 14-day growth, last-week / first-week
   ratio, smoothness of the last 7 days (std of log day-to-day changes;
   breakouts grow smoothly, noisy games do not), share of up days,
   acceleration, and launch-specific terms (single-day launches at
   700-1,500 visits on day one broke out 45% of the time in practice).
   For new launches the growth and smoothness are computed over the
   non-zero days only.
3. Week type: the platform drift of established games (visits >= 25,000)
   separates weeks where nothing broke out (drift clearly negative) from
   the rest. In a no-breakout week the answer is the empty list, which is
   the only passing answer there.
4. List length: the number of pool games with model probability above 0.7
   tracks how many breakouts a week holds, so the list is that count
   clamped to 3..10 (fewer picks in quiet weeks, a full 10 in viral ones:
   extra wrong picks dilute the DCG score).

Pure standard library, deterministic (ties broken by game id), no network.
"""

import json
import math
import os
import statistics
import sys

# Logistic weights, fitted on the 12 public practice snapshots (pool games
# only, L2-regularised). Feature order matches FEATURES below; the model
# uses standardised features: z = sum(W[i] * (x[i] - MU[i]) / SD[i]).
W = [-2.909751, 0.481892, 0.310891, 1.210304, 0.065146, -0.25033,
     -0.209632, -0.363417, 0.761653, 0.414204, 0.443039, 0.641329,
     -0.567027, -0.114623, 1.506931, -1.526629, -0.854765, -1.368212,
     -0.064644, -0.58949, 0.356212, 0.45438, 0.313165, -0.587021,
     0.260116, -0.481401, 0.544035]
MU = [0.0, 5.698416, 33.32671, 0.069066, 0.024852, 0.388451, 0.004223,
      2.254249, 0.052841, 13.868241, -2.352633, 5.839759, 1.628968,
      2.506759, 0.224433, 87.460379, 0.285802, 0.355897, 0.629265,
      -0.166395, 0.141343, 0.068241, 0.385813, 0.103675, 0.089239,
      0.024934, 1.923262]
SD = [1.0, 0.924533, 10.38344, 0.141712, 0.046932, 0.487398, 0.113208,
      2.901218, 0.030024, 7.964234, 0.952452, 0.914499, 0.978888,
      1.498078, 0.191302, 186.726719, 0.3233, 0.395276, 0.213689,
      0.385131, 0.395747, 0.25216, 1.453277, 0.304838, 0.285088,
      0.155925, 0.896784]

ELIGIBLE_MAX = 25000
TARGET = 100000
NO_BREAKOUT_SLOPE = -0.008
HIGH_PROB = 0.7


def log_slope(vals):
    """Slope of log(max(v, 1)) against day index (least squares)."""
    n = len(vals)
    if n < 2:
        return 0.0
    ys = [math.log(v if v > 1 else 1.0) for v in vals]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for i, y in enumerate(ys):
        dx = i - mx
        num += dx * (y - my)
        den += dx * dx
    return num / den if den else 0.0


def smooth(vals):
    """Population std of day-to-day log changes (0 for <2 values)."""
    if len(vals) < 2:
        return 0.0
    diffs = [math.log(b if b > 1 else 1.0) - math.log(a if a > 1 else 1.0)
             for a, b in zip(vals, vals[1:])]
    if len(diffs) < 2:
        return 0.0
    return statistics.pstdev(diffs)


def mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


def features(g):
    """Return (in_pool, feature vector) for one game record."""
    d = [float(x) for x in g["daily_visits"]]
    v = float(g["visits"])
    nz = sum(1 for x in d if x > 0)
    l1 = d[-1]
    l3 = mean(d[-3:])
    l7 = mean(d[-7:])
    need = (TARGET - v) / 30.0
    nzvals = [x for x in d if x > 0]
    if nz <= 4:
        g7 = log_slope(nzvals)
        g3 = g7
        sm7 = smooth(nzvals)
        sm14 = sm7
        upf = 1.0 if (len(nzvals) >= 2 and nzvals[-1] >= nzvals[-2]) else 0.5
    else:
        g7 = log_slope(d[-7:])
        g3 = log_slope(d[-3:])
        sm7 = smooth(d[-7:])
        sm14 = smooth(d)
        tail = d[-7:]
        upf = (sum(1 for a, b in zip(tail, tail[1:]) if b > a)
               / max(len(tail) - 1, 1))
    g14 = log_slope(d)
    lg3 = math.log(l3 if l3 > 1 else 1.0)
    log_l1 = math.log(l1 if l1 > 1 else 1.0)
    log_l3 = math.log(l3 if l3 > 1 else 1.0)
    log_need = math.log(need if need > 1 else 1.0)
    new = 1.0 if nz <= 4 else 0.0
    spike = max(d) / (l3 if l3 > 1 else 1.0)
    first7 = mean(d[:7])
    x = [
        1.0,
        lg3, lg3 * lg3,
        g7, g7 * g7,
        new, new * g7, new * log_l1,
        g["favorites"] / (v if v > 0 else 1.0),
        float(g["avg_session_min"]),
        log_l3 - log_need,
        log_l1,
        spike,
        math.log(g["days_since_release"] if g["days_since_release"] > 1 else 1.0),
        g14,
        l7 / (first7 if first7 > 1 else 1.0),
        sm7, sm14, upf,
        g3 - g14,
        log_l1 - log_l3,
        1.0 if nz == 1 else 0.0,
        (1.0 if nz == 1 else 0.0) * log_l1,
        1.0 if nz == 2 else 0.0,
        1.0 if (nz <= 4 and 700 <= l1 < 1500) else 0.0,
        1.0 if (nz <= 4 and l1 >= 1500) else 0.0,
        math.log(nz if nz > 1 else 1.0),
    ]
    # Pool rule: recent level in the breakout band with steady growth,
    # or a brand-new launch. (g7_pool is the raw 7-day slope over the
    # full series, zeros included, as fitted.)
    g7_pool = log_slope(d[-7:])
    in_pool = (100 <= l3 < 1500 and 0 <= g7_pool < 0.35) or nz <= 4
    return in_pool, x


def probability(x):
    z = 0.0
    for wi, xi, mu, sd in zip(W, x, MU, SD):
        z += wi * (xi - mu) / sd
    if z > 30.0:
        z = 30.0
    elif z < -30.0:
        z = -30.0
    return 1.0 / (1.0 + math.exp(-z))


def platform_slope(games):
    """Log-linear slope of the established games' total daily visits."""
    est = [g for g in games if g["visits"] >= ELIGIBLE_MAX]
    if not est:
        est = games
    if not est:
        return 0.0
    n = len(est[0]["daily_visits"])
    totals = [0.0] * n
    for g in est:
        for t, val in enumerate(g["daily_visits"]):
            totals[t] += float(val)
    ys = [math.log(t if t > 1 else 1.0) for t in totals]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for i, y in enumerate(ys):
        dx = i - mx
        num += dx * (y - my)
        den += dx * dx
    return num / den if den else 0.0


def rank_snapshot(snap):
    games = snap.get("games", [])
    slope = platform_slope(games)
    if slope < NO_BREAKOUT_SLOPE:
        return []
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_MAX:
            continue
        in_pool, x = features(g)
        if not in_pool:
            continue
        scored.append((probability(x), g["id"]))
    if not scored:
        return []
    scored.sort(key=lambda t: (-t[0], t[1]))
    strong = sum(1 for p, _ in scored if p > HIGH_PROB)
    k = strong
    if k < 3:
        k = 3
    if k > 10:
        k = 10
    return [gid for _, gid in scored[:k]]


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    ranked = rank_snapshot(snap)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")
    try:
        os.chmod(out_path, 0o644)
    except OSError:
        pass


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if len(argv) > 1:
        in_path = argv[1]
        if len(argv) > 2:
            out_path = argv[2]
        else:
            base = os.path.basename(in_path)
            stem = base[:-3] if base.endswith(".in") else base
            out_path = os.path.join(out_dir, stem + ".out")
        process_file(in_path, out_path)
        return 0
    if os.path.isdir(in_dir):
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    else:
        names = []
    if not names and os.path.isfile(in_dir):
        process_file(in_dir, os.path.join(
            out_dir, os.path.basename(in_dir)[:-3] + ".out"
            if in_dir.endswith(".in") else "answer.out"))
        return 0
    for name in names:
        stem = name[:-3]
        process_file(os.path.join(in_dir, name),
                     os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
