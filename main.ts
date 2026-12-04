// Undervisited Radar — a forecaster for the make.fun bounty
// "Undervisited Radar: Rank the Next Roblox Breakout".
//
// Each case is one JSON snapshot of Roblox games (their last 14 days of
// daily visits plus a few totals). The program ranks the eligible games
// (fewer than 25,000 visits) that are most likely to pass 100,000 visits
// within 30 days, and writes at most 10 ids, best first, as
// {"ranked": [...]}.
//
// How the ranking works, in three layers:
//
//  1. A gradient-boosting model (model.json — 50 small trees fitted on
//     the kit's 12 public practice snapshots, where the breakouts are
//     known) scores every eligible game. Its 36 features describe the
//     shape of the game's last two weeks: how high the recent days run,
//     whether the log-growth slope is steep and steady, whether the last
//     days are a one-day spike or a sustained ramp, how fresh the launch
//     is, and two noisy "staying power" signals — the share of visits
//     that became favorites and the average session length — plus four
//     features that describe the whole platform that week.
//  2. The week itself is classified (quiet / normal / viral / nothing
//     broke out) from the median drift of the platform's games. Quiet
//     weeks only produce 2-4 breakouts, viral weeks 11-18, so the same
//     ranked list means something different in each.
//  3. The list length is chosen to maximise the expected official
//     (DCG-style) score under that week's breakout-count prior. On a
//     quiet week an extra wrong pick costs more than it can gain; on a
//     viral week the full ten picks pay; on a week where nothing broke
//     out the empty list is the only way to score 1.
//
// Nothing here is random, clock-driven, or networked: the same input
// always produces the same output bytes.
import { readdirSync, readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const MAX_VISITS_ELIGIBLE = 25000;
const GOAL_VISITS = 100000;
const DAYS_AHEAD = 30;
const MAX_PICKS = 10;

// ---------------------------------------------------------------------------
// Little statistics helpers. Empty inputs give 0, matching the fitting
// code (Python's statistics.mean/median on an empty list would raise, but
// the fitting code guards every call the same way).
// ---------------------------------------------------------------------------
function avg(xs: number[]): number {
  if (xs.length === 0) return 0;
  let total = 0;
  for (const x of xs) total += x;
  return total / xs.length;
}

function med(xs: number[]): number {
  if (xs.length === 0) return 0;
  const ordered = [...xs].sort((a, b) => a - b);
  const mid = ordered.length >> 1;
  return ordered.length % 2 === 1
    ? ordered[mid]
    : (ordered[mid - 1] + ordered[mid]) / 2;
}

// Population standard deviation (Python statistics.pstdev).
function sdPop(xs: number[]): number {
  if (xs.length === 0) return 0;
  const m = avg(xs);
  let acc = 0;
  for (const x of xs) acc += (x - m) * (x - m);
  return Math.sqrt(acc / xs.length);
}

// Ordinary-least-squares slope of ys on xs (0 when xs has no spread).
function olsSlope(xs: number[], ys: number[]): number {
  const mx = avg(xs);
  const my = avg(ys);
  let num = 0;
  let den = 0;
  for (let i = 0; i < xs.length; i++) {
    num += (xs[i] - mx) * (ys[i] - my);
    den += (xs[i] - mx) * (xs[i] - mx);
  }
  return den === 0 ? 0 : num / den;
}

const clamp = (x: number, lo: number, hi: number): number =>
  x < lo ? lo : x > hi ? hi : x;

// ---------------------------------------------------------------------------
// The fitted model. model.json is JSON-lines: line 0 is the header
// {init, lr, n_features}; every later line is one tree,
// {nodes: [[feature, threshold, left, right, value], ...]}. A node whose
// feature is -1 is a leaf holding its value. The raw score starts at the
// log-odds prior and adds lr * (leaf value) per tree; the probability is
// the sigmoid of that sum.
// ---------------------------------------------------------------------------
type GbmNode = [number, number, number, number, number];
type Gbm = { init: number; lr: number; trees: GbmNode[][] };

function readModel(file: string): Gbm {
  const lines = readFileSync(file, 'utf8')
    .split('\n')
    .filter((line) => line.trim() !== '');
  const header = JSON.parse(lines[0]) as { init: number; lr: number };
  const trees: GbmNode[][] = [];
  for (let i = 1; i < lines.length; i++) {
    trees.push((JSON.parse(lines[i]) as { nodes: GbmNode[] }).nodes);
  }
  return { init: header.init, lr: header.lr, trees };
}

function gbmProb(model: Gbm, x: number[]): number {
  let raw = model.init;
  for (const nodes of model.trees) {
    let i = 0;
    for (;;) {
      const [f, threshold, left, right, value] = nodes[i];
      if (f === -1) {
        raw += model.lr * value;
        break;
      }
      i = x[f] <= threshold ? left : right;
    }
  }
  return 1 / (1 + Math.exp(-raw));
}

// ---------------------------------------------------------------------------
// Snapshots.
// ---------------------------------------------------------------------------
type GameSnap = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

// The four week-level features: how the platform's daily totals drifted
// from the first week to the second (for established games and for all
// games), plus the median log-slope and the share of positive slopes
// among eligible games.
type WeekCtx = { driftEst: number; driftAll: number; medSlope: number; fracPos: number };

function groupDrift(games: GameSnap[]): number {
  if (games.length === 0) return 0;
  const days = games[0].daily_visits.length;
  const firstWeek = Math.min(7, days);
  const secondWeek = Math.min(14, days);
  let firstTotal = 0;
  let secondTotal = 0;
  for (let d = 0; d < firstWeek; d++) {
    let daySum = 0;
    for (const g of games) daySum += g.daily_visits[d];
    firstTotal += daySum;
  }
  for (let d = firstWeek; d < secondWeek; d++) {
    let daySum = 0;
    for (const g of games) daySum += g.daily_visits[d];
    secondTotal += daySum;
  }
  const a = firstTotal / Math.max(1, firstWeek);
  const b = secondTotal / Math.max(1, secondWeek - firstWeek);
  return (b - a) / Math.max(1, a);
}

function weekContext(games: GameSnap[]): WeekCtx {
  const established = games.filter((g) => g.visits >= MAX_VISITS_ELIGIBLE);
  const slopes: number[] = [];
  let positive = 0;
  let total = 0;
  for (const g of games) {
    if (g.visits >= MAX_VISITS_ELIGIBLE) continue;
    const d = g.daily_visits;
    const ys = d.map((y) => Math.log1p(y));
    const xs = d.map((_, i) => i);
    const slope = olsSlope(xs, ys);
    slopes.push(slope);
    total++;
    if (slope > 0) positive++;
  }
  return {
    driftEst: groupDrift(established),
    driftAll: groupDrift(games),
    medSlope: med(slopes),
    fracPos: total === 0 ? 0 : positive / total,
  };
}

// ---------------------------------------------------------------------------
// The 36 features, in exactly the order the model was fitted with.
// ---------------------------------------------------------------------------
function features(g: GameSnap, wk: WeekCtx): number[] {
  const d = g.daily_visits;
  const n = d.length;

  const last1 = d[n - 1];
  const last3 = avg(d.slice(-3));
  const last7 = avg(d.slice(-7));
  const med7 = med(d.slice(-7));
  const med14 = med(d);

  const nz: number[] = [];
  for (let i = 0; i < n; i++) if (d[i] > 0) nz.push(i);

  const logDays = d.map((y) => Math.log1p(y));
  const dayIdx = d.map((_, i) => i);
  const sl14 = olsSlope(dayIdx, logDays);
  // Slope over the last 7 days. The x values are the positions within
  // that window (0..6 for a full 14-day series); using the window's own
  // indices keeps the two arrays the same length even for a shorter
  // series, where a fixed [0..6] would overrun the y values.
  const last7Log = d.slice(-7).map((y) => Math.log1p(y));
  const sl7 = olsSlope(last7Log.map((_, i) => i), last7Log);

  // Slope and fit quality of the log curve over the days the game
  // actually had visits (falls back to the full-series slope).
  let sl = sl14;
  let r2 = 0;
  if (nz.length >= 3) {
    const ys = nz.map((i) => Math.log1p(d[i]));
    sl = olsSlope(nz, ys);
    const mx = avg(nz);
    const my = avg(ys);
    const intercept = my - sl * mx;
    let ssTot = 0;
    let ssRes = 0;
    for (let k = 0; k < nz.length; k++) {
      ssTot += (ys[k] - my) * (ys[k] - my);
      const fit = intercept + sl * nz[k];
      ssRes += (ys[k] - fit) * (ys[k] - fit);
    }
    r2 = ssTot > 0 ? 1 - ssRes / ssTot : 0;
  }

  const spike = Math.max(...d) / Math.max(1, med14);
  const last1VsPrev = n > 1 ? last1 / Math.max(1, Math.max(...d.slice(0, -1))) : 1;
  const grow = last7 / Math.max(1, avg(d.slice(0, 7)));
  const need = (GOAL_VISITS - g.visits) / DAYS_AHEAD;
  const favr = g.favorites / Math.max(1, g.visits);

  // How many of the last 6 day-to-day steps went up.
  let inc = 0;
  const tail = d.slice(-7);
  for (let i = 0; i + 1 < tail.length; i++) if (tail[i + 1] > tail[i]) inc++;

  // Spike-robust level of the last three days, and which way they point.
  const last3Days = d.slice(-3);
  const l3xm = n >= 3
    ? (last3Days[0] + last3Days[1] + last3Days[2] - Math.max(...last3Days)) / 2
    : last3;
  const med3 = med(last3Days);
  const prev3 = n >= 6 ? avg(d.slice(-6, -3)) : avg(d.slice(0, 7));
  const direction = last3 / Math.max(1, prev3);

  // New-launch ramp: today's level against the first day with visits.
  const firstNz = nz.length > 0 ? d[nz[0]] : 0;
  const ramp = nz.length > 0 ? last1 / Math.max(1, firstNz) : 1;
  const nzSpan = nz.length > 0 ? n - nz[0] : 0;

  // Damped exponential projection: fit the log curve on nonzero days,
  // take its level at the last day, then grow it for 30 days at half
  // the fitted rate (growth that fast rarely holds).
  let slnz = sl14;
  let projGain = last3 * DAYS_AHEAD;
  if (nz.length >= 3) {
    const ys = nz.map((i) => Math.log1p(d[i]));
    slnz = clamp(olsSlope(nz, ys), -0.1, 0.4);
    const mx = avg(nz);
    const my = avg(ys);
    const base = Math.exp(my + slnz * (n - 1 - mx)) - 1;
    let gain = 0;
    for (let k = 1; k <= DAYS_AHEAD; k++) gain += base * Math.exp(0.5 * slnz * k);
    projGain = gain;
  }

  const nz7 = d.slice(-7).filter((y) => y > 0);
  const cv7 = nz7.length >= 3 ? sdPop(nz7) / Math.max(1, avg(nz7)) : 1;
  const sess = g.avg_session_min;
  const isNew = nz.length <= 4 ? 1 : 0;

  const cover3 = Math.log1p(last3 / Math.max(1, need));
  const dirLog = Math.log(Math.max(0.05, direction));
  return [
    Math.log1p(last1),
    Math.log1p(last3),
    Math.log1p(last7),
    Math.log1p(med7),
    Math.log1p(med14),
    sl14,
    sl7,
    sl,
    r2,
    Math.log(spike + 1e-9),
    last1VsPrev,
    Math.log(Math.max(0.05, grow)),
    cover3,
    Math.log1p(last7 / Math.max(1, need)),
    favr,
    Math.log(Math.max(0.1, sess)),
    Math.log(g.days_since_release),
    nz.length,
    inc / 6,
    Math.log1p(g.visits),
    wk.driftEst,
    wk.driftAll,
    wk.medSlope,
    wk.fracPos,
    Math.log1p(l3xm),
    Math.log1p(med3),
    dirLog,
    Math.log(Math.max(0.05, ramp)),
    slnz,
    // projGain stays above -1 on any data the fitting code could read
    // (log1p would fail there); the floor only guards pathological
    // inputs against producing NaN.
    Math.log1p(Math.max(projGain, -0.999999)),
    cv7,
    favr * isNew,
    Math.log(Math.max(0.1, sess)) * isNew,
    nzSpan,
    Math.log1p(firstNz),
    cover3 * dirLog,
  ];
}

// ---------------------------------------------------------------------------
// Week kind, breakout-count priors, and the list length that maximises
// the expected official score.
// ---------------------------------------------------------------------------
type WeekKind = 'quiet' | 'normal' | 'viral' | 'none' | 'small';

function medRatio(games: GameSnap[]): number {
  const ratios: number[] = [];
  for (const g of games) {
    const first = avg(g.daily_visits.slice(0, 7));
    const second = avg(g.daily_visits.slice(7));
    if (first > 0) ratios.push(second / first);
  }
  return med(ratios) - 1;
}

function weekKind(games: GameSnap[]): WeekKind {
  const elig = games.filter((g) => g.visits < MAX_VISITS_ELIGIBLE);
  if (elig.length < 100) return 'small';
  const est = games.filter((g) => g.visits >= MAX_VISITS_ELIGIBLE);
  const mre = medRatio(elig);
  const mrest = medRatio(est);
  if (mre < -0.05 && mrest < -0.1) return 'none';
  if (mre > 0.15) return 'viral';
  if (mre > 0.02) return 'normal';
  return 'quiet';
}

// Breakout counts the bounty rules describe for each kind (quiet 2-4,
// normal 4-8, viral 11-18, none 0), spread over the counts the practice
// snapshots actually showed.
const BREAKOUT_PRIOR: Record<WeekKind, Array<[number, number]>> = {
  quiet: [[2, 0.3], [3, 0.4], [4, 0.3]],
  normal: [[4, 0.2], [5, 0.3], [6, 0.2], [7, 0.2], [8, 0.1]],
  viral: [[11, 0.1], [13, 0.2], [15, 0.3], [16, 0.2], [18, 0.2]],
  none: [[0, 1]],
  small: [[1, 1]],
};

// DCG weights: a breakout at rank i (0-based) earns 1/log2(i+2).
const RANK_W = Array.from({ length: MAX_PICKS }, (_, i) => 1 / Math.log2(i + 2));

function chooseListLength(sortedProbs: number[], kind: WeekKind): number {
  const prior = BREAKOUT_PRIOR[kind];
  let bestK = 0;
  let bestExpected = -1;
  for (let k = 0; k <= MAX_PICKS; k++) {
    let expected = 0;
    for (const [t, pt] of prior) {
      if (t === 0) {
        expected += pt * (k === 0 ? 1 : 0);
      } else {
        let num = 0;
        for (let i = 0; i < k; i++) num += sortedProbs[i] * RANK_W[i];
        let den = 0;
        for (let i = 0; i < Math.max(k, Math.min(t, MAX_PICKS)); i++) den += RANK_W[i];
        expected += pt * (num / den);
      }
    }
    if (expected > bestExpected) {
      bestExpected = expected;
      bestK = k;
    }
  }
  return bestK;
}

// ---------------------------------------------------------------------------
// One case: score the eligible games, sort by probability (original order
// breaks ties, so the output is stable), and cut the list at the length
// that maximises the expected score.
// ---------------------------------------------------------------------------
function rankSnapshot(model: Gbm, text: string): string {
  const clean = text.charCodeAt(0) === 0xfeff ? text.slice(1) : text;
  const snap = JSON.parse(clean) as { games: GameSnap[] };
  const games = snap.games ?? [];
  const wk = weekContext(games);
  const kind = weekKind(games);
  const elig = games.filter((g) => g.visits < MAX_VISITS_ELIGIBLE);
  const scored = elig.map((g, i) => ({
    id: String(g.id),
    p: gbmProb(model, features(g, wk)),
    i,
  }));
  scored.sort((a, b) => (b.p - a.p) || (a.i - b.i));
  const k = chooseListLength(scored.map((s) => s.p), kind);
  const ranked = scored.slice(0, k).map((s) => s.id);
  return JSON.stringify({ ranked }) + '\n';
}

// ---------------------------------------------------------------------------
// Driver: every *.in in the input directory becomes a *.out next door.
// ---------------------------------------------------------------------------
const model = readModel(join(dirname(fileURLToPath(import.meta.url)), 'model.json'));
if (!existsSync(OUT_DIR)) mkdirSync(OUT_DIR, { recursive: true });
for (const name of readdirSync(IN_DIR)) {
  if (!name.endsWith('.in')) continue;
  const text = readFileSync(join(IN_DIR, name), 'utf8');
  writeFileSync(join(OUT_DIR, name.slice(0, -3) + '.out'), rankSnapshot(model, text));
}
