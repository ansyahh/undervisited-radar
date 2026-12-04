[![make.fun competition](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ansyahh/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ansyahh/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar

A forecaster built for the [make.fun bounty "Undervisited Radar: Rank the Next Roblox Breakout"](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

One program, `main.ts` (Node 22, no dependencies), reads a snapshot of
Roblox game records and writes a ranked shortlist of the eligible games
(under 25,000 visits) most likely to pass 100,000 visits within the next
30 days. It reads `/input/<id>.in` and writes `/output/<id>.out` for each
case (`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` override the paths).

## How it picks

- **Per-game model** — every eligible game is scored by a small
  gradient-boosting model (`model.json`: 50 depth-3 trees, fitted on the
  kit's 12 public practice snapshots, whose breakouts are known). Its 36
  features describe the shape of a game's last 14 days: its level, its
  log-growth slope, how smooth that growth is, whether the recent days are
  a spike or a sustained ramp, how new the launch is, a damped projection
  of the next 30 days, and two noisy "staying power" signals — its
  favorites share and its session length — plus four week-level features
  describing the whole platform that week.
- **Spike trap** — a single huge day does not fool it: the model weighs
  the spike-robust level (last 3 days excluding the max) and the
  smoothness of the log-linear fit, so one-day spikes rank below steady
  growers and genuine new launches.
- **Week kind** — the week is classified quiet / normal / viral / nothing
  broke out from the platform's median drift (established games included).
  The list length then maximises the expected official score under that
  kind's breakout-count prior: short lists on quiet weeks (a wrong extra
  pick costs more than it can gain when only 2–4 games break out), ten
  picks on viral weeks, and an empty list when the week looks like one
  where nothing broke out (an empty list scores 1 there; any pick scores
  0).

## Validation (leave-one-snapshot-out on the 12 practice snapshots)

Fitting the same model on 11 snapshots and grading the held-out one with
the kit's checker, then choosing the list length by the week-kind rule:
**8.87 of 12 total score, 11 of 12 practice cases passed at the 0.4 bar**
(in-sample fit on all 12: 10.07/12). The three no-breakout practice weeks
are all answered with an empty list (score 1 each).

## Run it locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=path/to/kit/examples/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Score the outputs with the kit's checker:

```sh
for f in path/to/kit/examples/input/*.in; do
  id=$(basename "$f" .in)
  node path/to/kit/examples/reference/checker/pack/main.ts "$f" \
    "path/to/kit/examples/reference/$id.out" "out/$id.out"
done
```

Grade it the way the server does (from the bounty kit directory):

```sh
node cli/makefun.mjs grade-local --kit . --bot /path/to/undervisited-radar --driver process
```

## Files

- `main.ts` — the forecaster (entrypoint, written by hand).
- `model.json` — the fitted gradient-boosting model (one JSON object per
  line: a header, then one tree per line), fitted on the 12 public
  practice snapshots in the bounty kit.
- `LICENSE` — MIT.
