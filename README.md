# Undervisited Radar

[![Competition](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ansyahh/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ansyahh/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

Given one JSON snapshot of Roblox games — each with 14 days of daily
visits plus totals — it ranks the eligible games (under 25,000 visits)
most likely to pass 100,000 visits within 30 days, and writes at most
10 ids, best first.

## How it picks

Three layers, all deterministic:

1. **A gradient-boosting model** (`model.json`: 50 depth-3 trees) scores
   every eligible game. It was fitted on the kit's 12 public practice
   snapshots, where the breakouts are known. Its 36 features describe the
   shape of a game's last two weeks — recent level, log-growth slope and
   how steady it is, whether the recent days are a one-day spike or a
   sustained ramp, how fresh the launch is, and two noisy "staying
   power" signals (favorites share, session length) — plus four
   week-level features describing the whole platform that week.
2. **The week is classified** (quiet / normal / viral / nothing broke
   out) from the median drift of the platform's games. Quiet weeks only
   produce 2–4 breakouts, viral weeks 11–18, so the same ranked list
   means something different in each.
3. **The list length is chosen** to maximise the expected official
   (DCG-style) score under that week's breakout-count prior: short lists
   on quiet weeks (a wrong extra pick costs more than it can gain),
   the full ten on viral weeks, and an empty list when the week looks
   like one where nothing broke out (the empty list scores 1 there, any
   pick scores 0).

## Running it

Node 22+, no dependencies. Input files are `*.in` in
`$MAKEFUN_INPUT_DIR` (default `/input`); each produces a matching
`*.out` in `$MAKEFUN_OUTPUT_DIR` (default `/output`) containing
`{"ranked": [...]}`.

```sh
MAKEFUN_INPUT_DIR=examples/input MAKEFUN_OUTPUT_DIR=/tmp/out node main.ts
```

## Validation

On the kit's 13 dev cases (1 example + 12 practice snapshots) the
entry passes all of them: the example scores 1.0 and every practice
snapshot scores above the 0.4 bar. Two runs over the same input write
byte-identical outputs. Leave-one-snapshot-out cross-validation of the
same design scores 8.87/12 in total, with 11 of 12 snapshots passing
the 0.4 bar.

## Files

- `main.ts` — the entry point: I/O, the 36 features, week
  classification, list-length choice.
- `model.json` — the fitted gradient-boosting model (1 header line +
  50 tree lines), exported from the Python fitting code; the feature
  order in `main.ts` must match the order the model was fitted with.
- `README.md` — this file.
- `LICENSE` — MIT.
