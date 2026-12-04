# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/h05meigames2/radar-04des26/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/h05meigames2/radar-04des26/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [make.fun bounty "Undervisited Radar: Rank the Next Roblox Breakout"](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) ($500 USDC).

## What it does

`main.py` reads one snapshot of Roblox game records (`{"snapshot_date", "games": [...]}`) from `/input/<id>.in` and writes a ranked shortlist of at most 10 eligible game ids (under 25,000 total visits) to `/output/<id>.out` — the games most likely to pass 100,000 visits within the next 30 days, likeliest first. Pure Python 3.13 standard library, no network, deterministic, ~0.1 s per case.

## How it works

A regression forecaster with week-aware list lengths, fitted on the 12 public practice snapshots (leave-one-case-out validated: 12/12 practice cases pass the 0.4 bar, dev total 8.72/12; the shipped model, trained on all 12, scores 8.78 on practice with the worked example at 1.0):

1. **Level and growth.** Per game, a log-linear fit over its non-zero daily counts estimates its current daily level and daily growth multiplier. Growth is shrunk toward 1 by history length (short histories are noisy) and capped tighter the shorter the history, so a brand-new launch cannot claim explosive growth from two or three rising days. One-day spikes are winsorised out of the level via the median.
2. **Lower-confidence-bound scoring.** A linear model predicts log(30-day visits) from level, growth, need, favourite share, session length, age, history length, spike ratio and growth interactions. The score discounts that prediction by the residual spread of games with the same history length, divides by the visits still needed to reach 100,000, and adds a growth bonus — so short-history games are only picked when their evidence is strong.
3. **Week type.** The platform's own drift separates the week kinds: the median last-7-days / first-7-days daily-visits ratio over eligible games is below 0.95 in no-breakout weeks, 0.95–1.02 in quiet weeks, 1.02–1.20 in normal weeks and above 1.20 in viral weeks. In a no-breakout week the answer is the empty list — the only passing answer there.
4. **List length.** The list is 2 in quiet weeks, 5 in normal weeks and 10 in viral weeks. The DCG denominator is max(list length, breakout count), so in a quiet week (2–4 breakouts) a third pick that is not a breakout can only hurt; a short list with the surest grower first is what clears the bar.

## Run

```sh
python3 main.py                  # reads /input/*.in, writes /output/*.out
python3 main.py in.json out.json # single case: input path, output path
```

## License

MIT — see [LICENSE](LICENSE).
