// Undervisited Radar — forecaster for the make.fun bounty
// "Undervisited Radar: Rank the Next Roblox Breakout".
//
// Reads one snapshot of Roblox game records per case from
// $MAKEFUN_INPUT_DIR (default /input), one JSON object per *.in file, and
// writes a ranked shortlist of at most 10 game ids to the matching *.out
// file in $MAKEFUN_OUTPUT_DIR (default /output).
//
// How it picks: every eligible game (under 25,000 visits) is scored by a
// small gradient-boosting model (model.json, 50 depth-3 trees) fitted on
// the kit's 12 public practice snapshots, whose breakouts are known. The
// model's features describe the shape of a game's last 14 days — its level,
// its log-growth slope, how smooth that growth is, whether the recent days
// are a spike or a sustained ramp, how new the launch is, and two noisy
// "staying power" signals, its favorites share and its session length —
// plus four week-level features that describe the whole platform that
// week. The week is then classified (quiet / normal / viral / nothing
// broke out) from the platform's median drift, and the list length is
// chosen to maximise the expected official score under that week's
// breakout-count prior: short lists on quiet weeks (a wrong extra pick
// costs more than it can gain when only 2-4 games break out), ten picks
// on viral weeks, and an empty list when the week looks like one where
// nothing broke out (an empty list scores 1 there, any pick scores 0).
//
// Determinism: no randomness, no clock, no network — two runs over the
// same input write the same bytes.
import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------------------
// Small numeric helpers (mean/median of an empty list are 0, as in the
// fitting code).
// ---------------------------------------------------------------------------
function mean(xs: number[]): number {
  if (xs.length === 0) return 0;
  let s = 0;
  for (const x of xs) s += x;
  return s / xs.length;
}

function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function pstdev(xs: number[]): number {
  if (xs.length === 0) return 0;
  const m = mean(xs);
  let s = 0;
  for (const x of xs) s += (x - m) * (x - m);
  return Math.sqrt(s / xs.length);
}

function logSlope(xs: number[], ys: number[]): number {
  const mx = mean(xs);
  const my = mean(ys);
  let num = 0;
  let den = 0;
  for (let i = 0; i < xs.length; i++) {
    num += (xs[i] - mx) * (ys[i] - my);
    den += (xs[i] - mx) * (xs[i] - mx);
  }
  return den === 0 ? 0 : num / den;
}

const log1p = (x: number): number => Math.log(1 + x);

// ---------------------------------------------------------------------------
// Model: gradient boosting exported as JSON-lines (model.json next to this
// file). Line 0 is the header {init, lr, n_features}; each following line
// is one tree: {nodes: [[feature, threshold, left, right, value], ...]}.
// A node with feature -1 is a leaf. Raw score = init + lr * sum of leaf
// values; probability = sigmoid(raw).
// ---------------------------------------------------------------------------
type TreeNode = [number, number, number, number, number];
type Model = { init: number; lr: number; trees: TreeNode[][] };

function loadModel(): Model {
  const here = dirname(fileURLToPath(import.meta.url));
  const text = readFileSync(join(here, 'model.json'), 'utf8');
  const lines = text.split('\n').filter((l) => l.trim() !== '');
  const header = JSON.parse(lines[0]) as { init: number; lr: number; n_features: number };
  const trees: TreeNode[][] = [];
  for (let i = 1; i < lines.length; i++) {
    trees.push((JSON.parse(lines[i]) as { nodes: TreeNode[] }).nodes);
  }
  return { init: header.init, lr: header.lr, trees };
}

function modelProb(model: Model, x: number[]): number {
  let raw = model.init;
  for (const nodes of model.trees) {
    let i = 0;
    for (;;) {
      const [f, th, left, right, val] = nodes[i];
      if (f === -1) {
        raw += model.lr * val;
        break;
      }
      i = x[f] <= th ? left : right;
    }
  }
  return 1 / (1 + Math.exp(-raw));
}

// ---------------------------------------------------------------------------
// Snapshot types and features. The feature order must match the order the
// model was fitted with (36 features; see the fitting notes in README.md).
// ---------------------------------------------------------------------------
type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

type Week = { driftEst: number; driftAll: number; medSlope: number; fracPos: number };

function weekFeatures(games: Game[]): Week {
  const n = games.length > 0 ? games[0].daily_visits.length : 14;
  const half = Math.floor(n / 2);
  const drift = (gs: Game[]): number => {
    if (gs.length === 0) return 0;
    let first = 0;
    let second = 0;
    for (const g of gs) {
      first += mean(g.daily_visits.slice(0, half));
      second += mean(g.daily_visits.slice(half));
    }
    const a = first / gs.length;
    const b = second / gs.length;
    return (b - a) / Math.max(1, a);
  };
  const est = games.filter((g) => g.visits >= 25000);
  const slopes: number[] = [];
  let pos = 0;
  let tot = 0;
  for (const g of games) {
    if (g.visits >= 25000) continue;
    const d = g.daily_visits;
    const ly = d.map((y) => Math.log(y + 1));
    const xs = d.map((_, i) => i);
    const sl = logSlope(xs, ly);
    slopes.push(sl);
    tot++;
    if (sl > 0) pos++;
  }
  return {
    driftEst: drift(est),
    driftAll: drift(games),
    medSlope: median(slopes),
    fracPos: tot === 0 ? 0 : pos / tot,
  };
}

function gameFeatures(g: Game, week: Week): number[] {
  const d = g.daily_visits;
  const n = d.length;
  const last1 = d[n - 1];
  const last3 = mean(d.slice(-3));
  const last7 = mean(d.slice(-7));
  const med7 = median(d.slice(-7));
  const med14 = median(d);
  const nz: number[] = [];
  for (let i = 0; i < n; i++) if (d[i] > 0) nz.push(i);

  const ly = d.map((y) => Math.log(y + 1));
  const idx = d.map((_, i) => i);
  const sl14 = logSlope(idx, ly);
  const sl7 = logSlope([0, 1, 2, 3, 4, 5, 6], d.slice(-7).map((y) => Math.log(y + 1)));

  let sl = sl14;
  let r2 = 0;
  if (nz.length >= 3) {
    const ys = nz.map((i) => Math.log(d[i] + 1));
    sl = logSlope(nz, ys);
    const mx = mean(nz);
    const my = mean(ys);
    const inter = my - sl * mx;
    let ssTot = 0;
    let ssRes = 0;
    for (let k = 0; k < nz.length; k++) {
      ssTot += (ys[k] - my) * (ys[k] - my);
      const fit = inter + sl * nz[k];
      ssRes += (ys[k] - fit) * (ys[k] - fit);
    }
    r2 = ssTot > 0 ? 1 - ssRes / ssTot : 0;
  }

  const spike = Math.max(...d) / Math.max(1, med14);
  const last1VsPrev = n > 1 ? last1 / Math.max(1, Math.max(...d.slice(0, -1))) : 1;
  const grow = last7 / Math.max(1, mean(d.slice(0, 7)));
  const need = (100000 - g.visits) / 30;
  const favr = g.favorites / Math.max(1, g.visits);
  let inc = 0;
  const tail = d.slice(-7);
  for (let i = 0; i + 1 < tail.length; i++) if (tail[i + 1] > tail[i]) inc++;

  // Spike-robust level, recent direction, new-launch ramp, projection.
  const l3 = d.slice(-3);
  const l3xm = (l3[0] + l3[1] + l3[2] - Math.max(...l3)) / 2;
  const med3 = median(l3);
  const prev3 = n >= 6 ? mean(d.slice(-6, -3)) : mean(d.slice(0, 7));
  const direction = last3 / Math.max(1, prev3);
  const firstNz = nz.length > 0 ? d[nz[0]] : 0;
  const ramp = last1 / Math.max(1, firstNz);
  let slnz = sl14;
  let projGain = last3 * 30;
  if (nz.length >= 3) {
    const ys = nz.map((i) => Math.log(d[i] + 1));
    slnz = Math.max(-0.1, Math.min(0.4, logSlope(nz, ys)));
    const mx = mean(nz);
    const my = mean(ys);
    const base = Math.exp(my + slnz * (n - 1 - mx)) - 1;
    let tot = 0;
    for (let k = 1; k <= 30; k++) tot += base * Math.exp(0.5 * slnz * k);
    projGain = tot;
  }
  const nz7 = d.slice(-7).filter((y) => y > 0);
  const cv7 = nz7.length >= 3 ? pstdev(nz7) / Math.max(1, mean(nz7)) : 1;
  const sess = g.avg_session_min;
  const isNew = nz.length <= 4 ? 1 : 0;
  const nzSpan = nz.length > 0 ? n - nz[0] : 0;

  const cover3 = log1p(last3 / Math.max(1, need));
  return [
    log1p(last1), log1p(last3), log1p(last7), log1p(med7), log1p(med14),
    sl14, sl7, sl, r2, Math.log(spike + 1e-9), last1VsPrev, Math.log(Math.max(0.05, grow)),
    cover3, log1p(last7 / Math.max(1, need)),
    favr, Math.log(Math.max(0.1, sess)), Math.log(g.days_since_release),
    nz.length, inc / 6, log1p(g.visits),
    week.driftEst, week.driftAll, week.medSlope, week.fracPos,
    log1p(l3xm), log1p(med3), Math.log(Math.max(0.05, direction)),
    Math.log(Math.max(0.05, ramp)), slnz, log1p(Math.max(0, projGain)), cv7,
    favr * isNew, Math.log(Math.max(0.1, sess)) * isNew, nzSpan,
    log1p(firstNz), cover3 * Math.log(Math.max(0.05, direction)),
  ];
}

// ---------------------------------------------------------------------------
// Week kind from the platform's median drift, and the list length that
// maximises the expected official score under that kind's breakout prior.
// ---------------------------------------------------------------------------
function medRatio(gs: Game[]): number {
  const rs: number[] = [];
  for (const g of gs) {
    const d = g.daily_visits;
    const half = Math.floor(d.length / 2);
    const a = mean(d.slice(0, half));
    const b = mean(d.slice(half));
    if (a > 0) rs.push(b / a);
  }
  return median(rs) - 1;
}

type Kind = 'quiet' | 'normal' | 'viral' | 'none' | 'small';

function kindOf(games: Game[]): Kind {
  const elig = games.filter((g) => g.visits < 25000);
  if (elig.length < 100) return 'small';
  const est = games.filter((g) => g.visits >= 25000);
  const mre = medRatio(elig);
  const mrest = medRatio(est);
  if (mre < -0.05 && mrest < -0.1) return 'none';
  if (mre > 0.15) return 'viral';
  if (mre > 0.02) return 'normal';
  return 'quiet';
}

// Breakout-count priors per kind, from the bounty rules (quiet 2-4,
// normal 4-8, viral 11-18, none 0) spread over the counts the practice
// snapshots showed.
const PRIORS: Record<Kind, Record<number, number>> = {
  quiet: { 2: 0.3, 3: 0.4, 4: 0.3 },
  normal: { 4: 0.2, 5: 0.3, 6: 0.2, 7: 0.2, 8: 0.1 },
  viral: { 11: 0.1, 13: 0.2, 15: 0.3, 16: 0.2, 18: 0.2 },
  none: { 0: 1 },
  small: { 1: 1 },
};

const W = Array.from({ length: 10 }, (_, i) => 1 / Math.log2(i + 2));

function bestLength(probs: number[], kind: Kind): number {
  const prior = PRIORS[kind];
  let bestK = 0;
  let bestE = -1;
  for (let k = 0; k <= 10; k++) {
    let e = 0;
    for (const [tStr, pt] of Object.entries(prior)) {
      const t = Number(tStr);
      if (t === 0) {
        e += pt * (k === 0 ? 1 : 0);
      } else {
        let num = 0;
        for (let i = 0; i < k; i++) num += probs[i] * W[i];
        let den = 0;
        for (let i = 0; i < Math.max(k, Math.min(t, 10)); i++) den += W[i];
        e += pt * (num / den);
      }
    }
    if (e > bestE) {
      bestE = e;
      bestK = k;
    }
  }
  return bestK;
}

// ---------------------------------------------------------------------------
// One case: read the snapshot, rank its eligible games, write the answer.
// ---------------------------------------------------------------------------
function solveCase(model: Model, text: string): string {
  const clean = text.charCodeAt(0) === 0xfeff ? text.slice(1) : text;
  const snap = JSON.parse(clean) as { games: Game[] };
  const games = snap.games ?? [];
  const week = weekFeatures(games);
  const kind = kindOf(games);
  const elig = games.filter((g) => g.visits < 25000);
  const scored = elig.map((g, i) => ({
    id: String(g.id),
    p: modelProb(model, gameFeatures(g, week)),
    i,
  }));
  // Highest probability first; the original order breaks ties so the
  // output is identical on every run.
  scored.sort((a, b) => (b.p - a.p) || (a.i - b.i));
  const probs = scored.map((s) => s.p);
  const k = bestLength(probs, kind);
  const ranked = scored.slice(0, k).map((s) => s.id);
  return JSON.stringify({ ranked }) + '\n';
}

const model = loadModel();
for (const name of readdirSync(INPUT_DIR)) {
  if (!name.endsWith('.in')) continue;
  const text = readFileSync(join(INPUT_DIR, name), 'utf8');
  const out = solveCase(model, text);
  writeFileSync(join(OUTPUT_DIR, name.slice(0, -3) + '.out'), out);
}
