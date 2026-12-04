# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/h05meigames2/radar-04des26/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/h05meigames2/radar-04des26/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [make.fun bounty "Undervisited Radar: Rank the Next Roblox Breakout"](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) ($500 USDC).

## What it does

`main.py` reads one snapshot of Roblox game records (`{"snapshot_date", "games": [...]}`) from `/input/<id>.in` and writes a ranked shortlist of at most 10 eligible game ids (under 25,000 total visits) to `/output/<id>.out` — the games most likely to pass 100,000 visits within the next 30 days, likeliest first. Pure Python 3.13 standard library, no network, deterministic, ~0.1 s per case.

## How it works

A two-stage forecaster, fitted on the 12 public practice snapshots (leave-one-case-out validated: 10/12 practice cases pass the 0.4 bar, dev total 7.83/12; the shipped model, trained on all 12, scores 8.44 in-sample with 11/13 cases passing including the worked example at 1.0):

1. **Candidate pool.** Games whose recent daily level sits in the band where breakouts actually happen (mean of the last 3 days between 100 and 1,500 visits/day, with a steady, non-spiky 7-day log slope), plus brand-new launches (4 or fewer non-zero days). In practice, games already at 1,500+ visits/day never broke out, and flat games or one-day spikes that fade almost never do.
2. **Logistic scoring.** Every pool game is scored on recent level, 7-day log growth, new-launch flags, favourite share, session length, recent level vs the daily visits still needed to reach 100,000, spike ratio, age, 14-day growth, last-week/first-week ratio, smoothness of the last 7 days (breakouts grow smoothly; noisy games do not), share of up days, acceleration, and launch-specific terms (a single-day launch at 700–1,500 visits on day one broke out 45% of the time in practice). For new launches, growth and smoothness are computed over the non-zero days only.
3. **Week type.** The platform drift of established games (25,000+ visits) separates weeks where nothing broke out (drift clearly negative) from the rest. In a no-breakout week the answer is the empty list — the only passing answer there.
4. **List length.** The number of pool games with model probability above 0.7 tracks how many breakouts a week holds, so the list is that count clamped to 3–10: fewer picks in quiet weeks, a full 10 in viral ones (extra wrong picks dilute the DCG score).

## Run

```sh
python3 main.py            # reads $MAKEFUN_INPUT_DIR/*.in, writes $MAKEFUN_OUTPUT_DIR/*.out
python3 main.py input.json # single file: input path as argv[1], output path as argv[2]
```

## License

MIT — see [LICENSE](LICENSE).
