// Nonogram solver: exact line solving by forward/backward dynamic
// programming, iterated to a fixed point, plus depth-first search that
// branches on whole-line placements. Deterministic: fixed search order
// and fixed per-puzzle node budgets, no clock, no randomness.
//
// A cell is 0 unknown, 1 filled, 2 empty. A grid is row-major.
//
// Speed matters: the line DP runs on scratch buffers reused across
// calls, and propagation is incremental — a search child only re-solves
// the lines its branch actually touched, because its parent grid was
// already at a fixed point.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Reusable scratch for one puzzle's line DP, sized to its longest
// line and longest clue. Grows on demand; solvePuzzle sizes it up
// front, lineForced/countPlacements grow it if ever called first.
let SCR = null;
function ensureScratch(maxL, maxK) {
  if (SCR && SCR.maxL >= maxL && SCR.maxK >= maxK) return;
  SCR = {
    maxL,
    maxK,
    fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
    bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
    preF: new Int32Array(maxL + 1),
    preE: new Int32Array(maxL + 1),
    canFill: new Uint8Array(maxL),
    out: new Int8Array(maxL),
    cnt: new Int32Array((maxK + 1) * (maxL + 1)),
  };
}

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s) => {
    const t = s.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y]));
  const cols = [];
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x]));
  return { width: w, height: h, rows, cols };
}

// Exact line solve. `state` is one line (length L) against `clue`.
// Returns an Int8Array of the cells every consistent placement agrees
// on (unknown where placements disagree), or null if no placement fits.
//
// fwd[j][p]: the first j blocks fit inside the first p cells.
// bwd[j][p]: blocks j..k-1 fit inside cells p..L-1.
// A cell can be empty when some split of the blocks leaves it out;
// it can be filled when some block covers it with a valid split on
// both sides.
function lineForced(state, clue) {
  const L = state.length;
  const k = clue.length;
  ensureScratch(L, k);
  const W1 = L + 1;
  const W2 = L + 2;
  const fwd = SCR.fwd;
  const bwd = SCR.bwd;
  const preF = SCR.preF;
  const preE = SCR.preE;
  for (let i = 0; i < L; i++) {
    preF[i + 1] = preF[i] + (state[i] === FILLED ? 1 : 0);
    preE[i + 1] = preE[i] + (state[i] === EMPTY ? 1 : 0);
  }
  const noF = (a, b) => preF[b] - preF[a] === 0;
  const noE = (a, b) => preE[b] - preE[a] === 0;

  for (let p = 0; p <= L; p++) fwd[p] = noF(0, p) ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let p = 1; p <= L; p++) {
      let ok = 0;
      if (state[p - 1] !== FILLED && fwd[base + p - 1]) {
        ok = 1;
      } else {
        const s = p - len;
        if (s >= 0 && noE(s, p)) {
          if (j === 1) {
            if (fwd[s]) ok = 1;
          } else if (s >= 1 && state[s - 1] !== FILLED && fwd[prev + s - 1]) {
            ok = 1;
          }
        }
      }
      fwd[base + p] = ok;
    }
  }
  if (!fwd[k * W1 + L]) return null;

  const kbase = k * W2;
  for (let p = 0; p <= L; p++) bwd[kbase + p] = noF(p, L) ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let p = L - 1; p >= 0; p--) {
      let ok = 0;
      if (state[p] !== FILLED && bwd[base + p + 1]) {
        ok = 1;
      } else {
        const e = p + len;
        if (e <= L && noE(p, e)) {
          if (j === k - 1) {
            if (bwd[kbase + e]) ok = 1;
          } else if (e < L && state[e] !== FILLED && bwd[next + e + 1]) {
            ok = 1;
          }
        }
      }
      bwd[base + p] = ok;
    }
  }

  const canFill = SCR.canFill;
  for (let i = 0; i < L; i++) canFill[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const leftBase = j * W1;
    const rightBase = (j + 1) * W2;
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      let left;
      if (j === 0) left = fwd[s] === 1;
      else left = s >= 1 && state[s - 1] !== FILLED && fwd[leftBase + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = bwd[kbase + e] === 1;
      else right = e < L && state[e] !== FILLED && bwd[rightBase + e + 1] === 1;
      if (!right) continue;
      for (let i = s; i < e; i++) canFill[i] = 1;
    }
  }

  const out = SCR.out;
  for (let i = 0; i < L; i++) {
    if (state[i] !== UNKNOWN) {
      out[i] = state[i];
      continue;
    }
    let canEmpty = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + i] && bwd[j * W2 + i + 1]) {
        canEmpty = 1;
        break;
      }
    }
    const f = canFill[i] === 1;
    if (!f && !canEmpty) return null;
    out[i] = f && !canEmpty ? FILLED : !f && canEmpty ? EMPTY : UNKNOWN;
  }
  return out;
}

// Line solving to a fixed point on `grid` (changed in place), starting
// from the dirty lines given. Only lines touched by a change are
// re-solved, so a search child re-solves a small cascade instead of
// the whole grid. Returns 'solved', 'stuck' or 'contradiction'.
function propagate(puz, grid, dirtyR, dirtyC) {
  const W = puz.width;
  const H = puz.height;
  const rBuf = new Int8Array(W);
  const cBuf = new Int8Array(H);
  let changed = true;
  while (changed) {
    changed = false;
    for (let y = 0; y < H; y++) {
      if (!dirtyR[y]) continue;
      dirtyR[y] = 0;
      for (let x = 0; x < W; x++) rBuf[x] = grid[y * W + x];
      const res = lineForced(rBuf, puz.rows[y]);
      if (res === null) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (res[x] !== rBuf[x]) {
          grid[y * W + x] = res[x];
          dirtyC[x] = 1;
          changed = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!dirtyC[x]) continue;
      dirtyC[x] = 0;
      for (let y = 0; y < H; y++) cBuf[y] = grid[y * W + x];
      const res = lineForced(cBuf, puz.cols[x]);
      if (res === null) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (res[y] !== cBuf[y]) {
          grid[y * W + x] = res[y];
          dirtyR[y] = 1;
          changed = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return 'stuck';
  }
  return 'solved';
}

// Number of placements of `clue` on `state`, capped at `cap`
// (returns cap when the true count is >= cap). Same DP shape as
// lineForced, but counting instead of deciding forced cells.
function countPlacements(state, clue, cap) {
  const L = state.length;
  const k = clue.length;
  ensureScratch(L, k);
  const W1 = L + 1;
  const cnt = SCR.cnt;
  const preF = SCR.preF;
  const preE = SCR.preE;
  for (let i = 0; i < L; i++) {
    preF[i + 1] = preF[i] + (state[i] === FILLED ? 1 : 0);
    preE[i + 1] = preE[i] + (state[i] === EMPTY ? 1 : 0);
  }
  const noF = (a, b) => preF[b] - preF[a] === 0;
  const noE = (a, b) => preE[b] - preE[a] === 0;
  const add = (a, b) => {
    const s = a + b;
    return s > cap ? cap : s;
  };
  for (let p = 0; p <= L; p++) cnt[p] = noF(0, p) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    cnt[base] = 0;
    for (let p = 1; p <= L; p++) {
      let v = state[p - 1] !== FILLED ? cnt[base + p - 1] : 0;
      const s = p - len;
      if (s >= 0 && noE(s, p)) {
        let b = 0;
        if (j === 1) b = cnt[s];
        else if (s >= 1 && state[s - 1] !== FILLED) b = cnt[prev + s - 1];
        v = add(v, b);
      }
      cnt[base + p] = v;
    }
  }
  return cnt[k * W1 + L];
}

// Every full placement of `clue` on `state`, as complete line values,
// in left-to-right order, at most `cap` of them. A placement is a
// complete assignment of the line: blocks placed, everything else empty.
function enumPlacements(state, clue, cap) {
  const L = state.length;
  const k = clue.length;
  const out = [];
  const cur = new Int8Array(L);
  // Cells still needed for blocks j..k-1, separators between them included.
  const need = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) {
    need[j] = need[j + 1] + clue[j] + (j < k - 1 ? 1 : 0);
  }
  function rec(j, pos) {
    if (out.length >= cap) return;
    // The cell just before pos is a separator: it must not be filled.
    if (pos > 0 && state[pos - 1] === FILLED) return;
    if (j === k) {
      for (let i = pos; i < L; i++) {
        if (state[i] === FILLED) return;
        cur[i] = EMPTY;
      }
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    const lastStart = L - need[j];
    for (let s = pos; s <= lastStart; s++) {
      // Cells before the block must be emptyable; a filled one there
      // blocks this and every later start, so stop.
      let bad = false;
      for (let i = pos; i < s; i++) {
        if (state[i] === FILLED) {
          bad = true;
          break;
        }
      }
      if (bad) break;
      for (let i = s; i < s + len; i++) {
        if (state[i] === EMPTY) {
          bad = true;
          break;
        }
      }
      if (bad) continue;
      for (let i = pos; i < s; i++) cur[i] = EMPTY;
      for (let i = s; i < s + len; i++) cur[i] = FILLED;
      if (s + len < L) cur[s + len] = EMPTY;
      rec(j + 1, s + len + 1);
      if (out.length >= cap) return;
    }
  }
  rec(0, 0);
  return out;
}

// Probing (failed literals) on a grid already at a fixed point.
// For each unknown cell, in fixed order, try it filled and empty on
// copies, propagating incrementally from just that cell's row and
// column. A value that contradicts forces the other value in the
// main grid, which is then propagated the same way. Repeats passes
// until one moves nothing. Bounded by `trialBudget` trials, so the
// work is deterministic. Returns 'solved' (grid holds a solution),
// 'stuck' or 'contradiction'.
function probeGrid(puz, grid, trialBudget) {
  const W = puz.width;
  const H = puz.height;
  let trials = 0;
  for (let pass = 0; pass < 50; pass++) {
    let changed = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (trials >= trialBudget) return { status: 'stuck', trials };
      const y = (cell / W) | 0;
      const x = cell % W;
      const gF = grid.slice();
      gF[cell] = FILLED;
      const dRF = new Uint8Array(H);
      dRF[y] = 1;
      const dCF = new Uint8Array(W);
      dCF[x] = 1;
      trials++;
      const sF = propagate(puz, gF, dRF, dCF);
      if (sF === 'solved') {
        grid.set(gF);
        return { status: 'solved', trials };
      }
      if (sF === 'contradiction') {
        grid[cell] = EMPTY;
        const dR = new Uint8Array(H);
        dR[y] = 1;
        const dC = new Uint8Array(W);
        dC[x] = 1;
        const s = propagate(puz, grid, dR, dC);
        if (s !== 'stuck') return { status: s, trials };
        changed = true;
        continue;
      }
      if (trials >= trialBudget) return { status: 'stuck', trials };
      const gE = grid.slice();
      gE[cell] = EMPTY;
      const dRE = new Uint8Array(H);
      dRE[y] = 1;
      const dCE = new Uint8Array(W);
      dCE[x] = 1;
      trials++;
      const sE = propagate(puz, gE, dRE, dCE);
      if (sE === 'solved') {
        grid.set(gE);
        return { status: 'solved', trials };
      }
      if (sE === 'contradiction') {
        grid[cell] = FILLED;
        const dR = new Uint8Array(H);
        dR[y] = 1;
        const dC = new Uint8Array(W);
        dC[x] = 1;
        const s = propagate(puz, grid, dR, dC);
        if (s !== 'stuck') return { status: s, trials };
        changed = true;
      }
    }
    if (!changed) break;
  }
  return { status: 'stuck', trials };
}

// Depth-first search over line placements. At each node the grid is
// propagated to a fixed point; then the line (row or column) with the
// fewest unknown cells is branched on: each of its placements in turn,
// or, when it has too many placements to enumerate, its first unknown
// cell tried filled then empty. `budget` counts nodes, so the search
// is deterministic and bounded by work, never by time. A child only
// re-propagates the lines its branch touched.
function solvePuzzle(puz, budget) {
  const W = puz.width;
  const H = puz.height;
  const maxL = Math.max(W, H);
  let maxK = 0;
  for (const c of puz.rows) maxK = Math.max(maxK, c.length);
  for (const c of puz.cols) maxK = Math.max(maxK, c.length);
  ensureScratch(maxL, maxK);
  let nodes = 0;
  const rBuf = new Int8Array(W);
  const cBuf = new Int8Array(H);

  // The line to branch on: the one with the fewest consistent
  // placements (ties: fewest unknown cells, rows before columns,
  // lowest index). Placement counts are capped, so this stays cheap.
  function branchLine(grid) {
    let bestIsRow = true;
    let bestIdx = 0;
    let bestUnknown = Infinity;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) n++;
      }
      if (n === 0) continue;
      for (let x = 0; x < W; x++) rBuf[x] = grid[y * W + x];
      const c = countPlacements(rBuf, puz.rows[y], 100000);
      if (c < bestCount || (c === bestCount && n < bestUnknown)) {
        bestCount = c;
        bestUnknown = n;
        bestIsRow = true;
        bestIdx = y;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) n++;
      }
      if (n === 0) continue;
      for (let y = 0; y < H; y++) cBuf[y] = grid[y * W + x];
      const c = countPlacements(cBuf, puz.cols[x], 100000);
      if (c < bestCount || (c === bestCount && n < bestUnknown)) {
        bestCount = c;
        bestUnknown = n;
        bestIsRow = false;
        bestIdx = x;
      }
    }
    return { isRow: bestIsRow, idx: bestIdx, unknown: bestUnknown, count: bestCount };
  }

  function dfs(grid, dirtyR, dirtyC) {
    if (nodes >= budget) return null;
    nodes++;
    const status = propagate(puz, grid, dirtyR, dirtyC);
    if (status === 'contradiction') return null;
    if (status === 'solved') return grid;
    const line = branchLine(grid);
    if (line.unknown === Infinity) return null;
    let state;
    let clue;
    if (line.isRow) {
      for (let x = 0; x < W; x++) rBuf[x] = grid[line.idx * W + x];
      state = rBuf;
      clue = puz.rows[line.idx];
    } else {
      for (let y = 0; y < H; y++) cBuf[y] = grid[y * W + line.idx];
      state = cBuf;
      clue = puz.cols[line.idx];
    }
    const placements = enumPlacements(state, clue, 512);
    if (line.count <= 512 && placements.length > 1) {
      for (const p of placements) {
        const g = grid.slice();
        const dR = new Uint8Array(H);
        const dC = new Uint8Array(W);
        if (line.isRow) {
          dR[line.idx] = 1;
          for (let x = 0; x < W; x++) {
            if (g[line.idx * W + x] === UNKNOWN) {
              g[line.idx * W + x] = p[x];
              dC[x] = 1;
            }
          }
        } else {
          dC[line.idx] = 1;
          for (let y = 0; y < H; y++) {
            if (g[y * W + line.idx] === UNKNOWN) {
              g[y * W + line.idx] = p[y];
              dR[y] = 1;
            }
          }
        }
        const sol = dfs(g, dR, dC);
        if (sol !== null) return sol;
        if (nodes >= budget) return null;
      }
      return null;
    }
    // One placement (or too many to enumerate): branch on a single cell.
    let cell = -1;
    if (line.isRow) {
      for (let x = 0; x < W; x++) {
        if (grid[line.idx * W + x] === UNKNOWN) {
          cell = line.idx * W + x;
          break;
        }
      }
    } else {
      for (let y = 0; y < H; y++) {
        if (grid[y * W + line.idx] === UNKNOWN) {
          cell = y * W + line.idx;
          break;
        }
      }
    }
    if (cell < 0) return null;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const dR = new Uint8Array(H);
      const dC = new Uint8Array(W);
      dR[(cell / W) | 0] = 1;
      dC[cell % W] = 1;
      const sol = dfs(g, dR, dC);
      if (sol !== null) return sol;
      if (nodes >= budget) return null;
    }
    return null;
  }

  // Root: propagate to a fixed point, then probe, then search from
  // the probed grid (already at a fixed point, so the search's first
  // propagation starts from empty dirty sets).
  const root = new Int8Array(W * H);
  const st0 = propagate(
    puz,
    root,
    new Uint8Array(H).fill(1),
    new Uint8Array(W).fill(1),
  );
  if (st0 === 'solved') return { sol: root, nodes };
  if (st0 === 'stuck') {
    const pr = probeGrid(puz, root, probeBudget(puz));
    if (pr.status === 'solved') return { sol: root, nodes };
    if (pr.status === 'contradiction') return { sol: null, nodes };
  }
  const sol = dfs(root, new Uint8Array(H), new Uint8Array(W));
  return { sol, nodes };
}

// Probing trial budget by puzzle size.
function probeBudget(puz) {
  const n = puz.width * puz.height;
  if (n <= 900) return 20000;
  if (n <= 2600) return 30000;
  return 8000;
}

// Node budget by puzzle size: the small puzzles get the most nodes
// per cell, the big ones a bounded total. The set is solved in input
// order, so the small puzzles finish first.
function nodeBudget(puz) {
  const n = puz.width * puz.height;
  if (n <= 900) return 30000;
  if (n <= 2600) return 12000;
  return 1000;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const puz = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { sol } = solvePuzzle(puz, nodeBudget(puz));
  let grid = sol;
  if (grid === null) {
    // Budget spent without a solution: fall back to the propagated
    // partial grid, unknowns left empty. Still a valid-format answer.
    grid = new Int8Array(puz.width * puz.height);
    // SCR is still the scratch solvePuzzle built for this puzzle.
    propagate(
      puz,
      grid,
      new Uint8Array(puz.height).fill(1),
      new Uint8Array(puz.width).fill(1),
    );
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) grid[i] = EMPTY;
    }
  }
  const lines = [];
  for (let y = 0; y < puz.height; y++) {
    let s = '';
    for (let x = 0; x < puz.width; x++) {
      s += grid[y * puz.width + x] === FILLED ? '#' : '.';
    }
    lines.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
}
