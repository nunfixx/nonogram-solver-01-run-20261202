// Nonogram solver: exact line solving (forward/backward DP over block placements),
// probing, and a deterministic depth-first search guided by line marginals.
// Reads /input/<id>/puzzle.txt for every id and writes /output/<id>/solution.txt.
// Only Node built-ins; no network, no clock, no randomness: two runs agree byte
// for byte. Work is budgeted in line solves, never in wall time.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0; // unknown
const F = 1; // filled '#'
const E = 2; // empty '.'

// ---- shared scratch for the line DP (grows to the longest line seen) ----
const S = { L: 0, fwd: null, bwd: null, fwdC: null, bwdC: null, noF: null, noE: null };
function scratch(L, k) {
  if (S.L < L || !S.fwd || S.fwd.length < (k + 1) * (L + 1)) {
    S.L = L;
    S.fwd = new Uint8Array((k + 1) * (L + 1));
    S.bwd = new Uint8Array((k + 1) * (L + 2));
    S.fwdC = new Float64Array((k + 1) * (L + 1));
    S.bwdC = new Float64Array((k + 1) * (L + 2));
    S.noF = new Int32Array(L + 1);
    S.noE = new Int32Array(L + 1);
  }
}

// Solve one line exactly: `out` gets the intersection of every placement of
// `clue` that agrees with the known cells of `line` (U/F/E). Returns false when
// no placement fits. When `marg` is given, it is filled with the fraction of
// placements that fill each cell, and the placement count is returned.
function solveLine(line, clue, out, marg) {
  const L = line.length;
  const k = clue.length;
  scratch(L, k);
  const fwd = S.fwd;
  const bwd = S.bwd;
  const noF = S.noF;
  const noE = S.noE;
  const W1 = L + 1;
  const W2 = L + 2;
  noF[0] = 0;
  noE[0] = 0;
  for (let i = 0; i < L; i++) {
    noF[i + 1] = noF[i] + (line[i] === F ? 1 : 0);
    noE[i + 1] = noE[i] + (line[i] === E ? 1 : 0);
  }
  const segNoF = (a, b) => noF[b] - noF[a] === 0;
  const segNoE = (a, b) => noE[b] - noE[a] === 0;
  // fwd[j*W1+i]: blocks 0..j-1 fit in cells [0,i).
  for (let i = 0; i <= L; i++) fwd[i] = segNoF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    for (let i = 0; i <= L; i++) {
      let ok = 0;
      if (i > 0 && line[i - 1] !== F && fwd[base + i - 1]) ok = 1;
      const s = i - len;
      if (!ok && s >= 0 && segNoE(s, i)) {
        if (j === 1) ok = fwd[s] ? 1 : 0;
        else ok = s >= 1 && line[s - 1] !== F && fwd[(j - 1) * W1 + s - 1] ? 1 : 0;
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W1 + L]) return false;
  // bwd[j*W2+i]: blocks j..k-1 fit in cells [i,L).
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = segNoF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    for (let i = L; i >= 0; i--) {
      let ok = 0;
      if (i < L && line[i] !== F && bwd[base + i + 1]) ok = 1;
      const e = i + len;
      if (!ok && e <= L && segNoE(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] ? 1 : 0;
        else ok = e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1] ? 1 : 0;
      }
      bwd[base + i] = ok;
    }
  }
  // A cell may be empty when some split of the blocks leaves it out, and may be
  // filled when some block covers it with a fitting prefix and suffix.
  const canE = new Uint8Array(L);
  const canF = new Uint8Array(L);
  for (let i = 0; i < L; i++) {
    if (line[i] === F) { canF[i] = 1; continue; }
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + i] && bwd[j * W2 + i + 1]) { canE[i] = 1; break; }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!segNoE(s, s + len)) continue;
      const left = j === 0 ? fwd[s] : s >= 1 && line[s - 1] !== F && fwd[j * W1 + s - 1];
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] : e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1];
      if (!right) continue;
      for (let i = s; i < e; i++) canF[i] = 1;
    }
  }
  for (let i = 0; i < L; i++) {
    if (!canE[i] && !canF[i]) return false;
    out[i] = canF[i] && canE[i] ? U : canF[i] ? F : E;
  }
  if (marg) {
    // Counting DP (floats; counts stay far below 2^53 here). A difference array
    // turns each valid (block, start) into a range add over its cells, so the
    // per-cell filled-placement count costs O(k*L) instead of O(k*L^2).
    const fwdC = S.fwdC;
    const bwdC = S.bwdC;
    for (let i = 0; i <= L; i++) fwdC[i] = segNoF(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      for (let i = 0; i <= L; i++) {
        let v = 0;
        if (i > 0 && line[i - 1] !== F) v += fwdC[base + i - 1];
        const s = i - len;
        if (s >= 0 && segNoE(s, i)) {
          if (j === 1) v += fwdC[s];
          else if (s >= 1 && line[s - 1] !== F) v += fwdC[(j - 1) * W1 + s - 1];
        }
        fwdC[base + i] = v;
      }
    }
    const total = fwdC[k * W1 + L];
    for (let i = 0; i <= L; i++) bwdC[k * W2 + i] = segNoF(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      for (let i = L; i >= 0; i--) {
        let v = 0;
        if (i < L && line[i] !== F) v += bwdC[base + i + 1];
        const e = i + len;
        if (e <= L && segNoE(i, e)) {
          if (j === k - 1) v += bwdC[k * W2 + e];
          else if (e < L && line[e] !== F) v += bwdC[(j + 1) * W2 + e + 1];
        }
        bwdC[base + i] = v;
      }
    }
    const diff = new Float64Array(L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!segNoE(s, s + len)) continue;
        const left = j === 0 ? fwdC[s] : s >= 1 && line[s - 1] !== F ? fwdC[j * W1 + s - 1] : 0;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwdC[k * W2 + e] : e < L && line[e] !== F ? bwdC[(j + 1) * W2 + e + 1] : 0;
        if (!right) continue;
        const v = left * right;
        diff[s] += v;
        diff[e] -= v;
      }
    }
    let run = 0;
    for (let i = 0; i < L; i++) {
      run += diff[i];
      marg[i] = line[i] !== U ? (line[i] === F ? 1 : 0) : total > 0 ? run / total : 0.5;
    }
    return total;
  }
  return 1;
}

// Does a fully known line (F/E only) match its clue exactly?
function lineMatches(line, clue) {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === F) run++;
    else if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

// Whether a full grid (no unknowns) satisfies every clue.
function verify(puz, grid) {
  const W = puz.width;
  const H = puz.height;
  for (let y = 0; y < H; y++) {
    if (!lineMatches(grid.subarray(y * W, (y + 1) * W), puz.rows[y])) return false;
  }
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!lineMatches(col, puz.cols[x])) return false;
  }
  return true;
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === U) n++;
  return n;
}

// Line solving to a fixed point. `dirtyRows`/`dirtyCols` limit the first pass
// (null means every line is dirty). Returns 'solved' | 'stuck' | 'contra'.
// work.n counts line solves, the budget unit.
function propagate(puz, grid, work, dirtyRows, dirtyCols) {
  const W = puz.width;
  const H = puz.height;
  const rowDirty = dirtyRows || new Uint8Array(H).fill(1);
  const colDirty = dirtyCols || new Uint8Array(W).fill(1);
  const rBuf = new Int8Array(W);
  const rOut = new Int8Array(W);
  const cBuf = new Int8Array(H);
  const cOut = new Int8Array(H);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rBuf[x] = grid[y * W + x]; if (rBuf[x] === U) unk++; }
      if (!unk) { if (!lineMatches(rBuf, puz.rows[y])) return 'contra'; continue; }
      work.n++;
      if (!solveLine(rBuf, puz.rows[y], rOut)) return 'contra';
      for (let x = 0; x < W; x++) {
        if (rOut[x] !== rBuf[x]) { grid[y * W + x] = rOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { cBuf[y] = grid[y * W + x]; if (cBuf[y] === U) unk++; }
      if (!unk) { if (!lineMatches(cBuf, puz.cols[x])) return 'contra'; continue; }
      work.n++;
      if (!solveLine(cBuf, puz.cols[x], cOut)) return 'contra';
      for (let y = 0; y < H; y++) {
        if (cOut[y] !== cBuf[y]) { grid[y * W + x] = cOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === U) return 'stuck';
  return verify(puz, grid) ? 'solved' : 'contra';
}

// One trial: copy the grid, set one cell, propagate with only its row and
// column dirty.
function trial(puz, grid, cell, value, work) {
  const g = grid.slice();
  g[cell] = value;
  const W = puz.width;
  const H = puz.height;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  return { grid: g, status: propagate(puz, g, work, dr, dc) };
}

// Probing: try every unknown cell both ways. A value that contradicts is ruled
// out; cells both trials agree on are kept. Repeats until a full pass moves
// nothing. `budget` caps the work spent.
function probe(puz, grid, work, budget) {
  let st = propagate(puz, grid, work);
  if (st !== 'stuck') return st;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== U) continue;
      if (work.n > budget) return 'stuck';
      const a = trial(puz, grid, cell, F, work);
      if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
      const b = trial(puz, grid, cell, E, work);
      if (b.status === 'solved' && a.status === 'contra') { grid.set(b.grid); return 'solved'; }
      if (work.n > budget) return 'stuck';
      if (a.status === 'contra' && b.status === 'contra') return 'contra';
      let changed = false;
      if (a.status === 'contra') { grid.set(b.grid); changed = true; }
      else if (b.status === 'contra') { grid.set(a.grid); changed = true; }
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === U && a.grid[i] !== U && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          const r = propagate(puz, grid, work);
          if (r !== 'stuck') return r;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

// Combined row+column marginals: for every unknown cell, the probability it is
// filled under its row's placements and under its column's, combined as if the
// two lines were independent evidence.
function marginals(puz, grid, work) {
  const W = puz.width;
  const H = puz.height;
  const prob = new Float64Array(W * H).fill(0.5);
  const rBuf = new Int8Array(W);
  const rMarg = new Float64Array(W);
  const rOut = new Int8Array(W);
  const cBuf = new Int8Array(H);
  const cMarg = new Float64Array(H);
  const cOut = new Int8Array(H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) rBuf[x] = grid[y * W + x];
    work.n++;
    if (solveLine(rBuf, puz.rows[y], rOut, rMarg)) {
      for (let x = 0; x < W; x++) prob[y * W + x] = rMarg[x];
    }
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) cBuf[y] = grid[y * W + x];
    work.n++;
    if (solveLine(cBuf, puz.cols[x], cOut, cMarg)) {
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        if (grid[i] === U) {
          const pr = prob[i];
          const pc = cMarg[y];
          const num = pr * pc;
          const den = num + (1 - pr) * (1 - pc);
          prob[i] = den > 0 ? num / den : 0.5;
        }
      }
    }
  }
  return prob;
}

// Depth-first search from `start` (already propagated). At each node, probe
// while the unknowns are few, then branch on the unknown cell whose combined
// marginal is furthest from a coin flip, trying its likelier value first.
// Returns the solved grid, or null when the budget runs out or the tree ends.
function search(puz, start, budget, probeThreshold) {
  const work = { n: 0 };
  const W = puz.width;
  const H = puz.height;
  const stack = [{ grid: start, cell: -1, val: -1 }];
  while (stack.length) {
    const frame = stack.pop();
    const g = frame.grid;
    if (frame.cell >= 0) {
      g[frame.cell] = frame.val;
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      dr[(frame.cell / W) | 0] = 1;
      dc[frame.cell % W] = 1;
      if (work.n > budget) return { grid: null, work: work.n };
      const st0 = propagate(puz, g, work, dr, dc);
      if (st0 === 'contra') continue;
      if (st0 === 'solved') return { grid: g, work: work.n };
    } else {
      if (work.n > budget) return { grid: null, work: work.n };
      const st0 = propagate(puz, g, work);
      if (st0 === 'contra') continue;
      if (st0 === 'solved') return { grid: g, work: work.n };
    }
    if (countUnknown(g) <= probeThreshold) {
      const st = probe(puz, g, work, budget);
      if (st === 'solved') return { grid: g, work: work.n };
      if (st === 'contra') continue;
      if (work.n > budget) return { grid: null, work: work.n };
    }
    const prob = marginals(puz, g, work);
    let best = -1;
    let bestScore = -1;
    for (let i = 0; i < g.length; i++) {
      if (g[i] !== U) continue;
      const s = Math.abs(prob[i] - 0.5);
      if (s > bestScore) { bestScore = s; best = i; }
    }
    if (best < 0) return { grid: null, work: work.n };
    const p = prob[best];
    const first = p >= 0.5 ? F : E;
    const second = first === F ? E : F;
    stack.push({ grid: g.slice(), cell: best, val: second });
    stack.push({ grid: g, cell: best, val: first });
  }
  return { grid: null, work: work.n };
}

// Solve one puzzle. Always returns a grid: the solution when found, otherwise
// the best-effort propagated grid (unknowns filled as empty) so the answer is
// still well-formed. Budgets are in line solves, shared through `shared`.
function solvePuzzle(puz, shared) {
  const cells = puz.width * puz.height;
  const ownCap = cells <= 900 ? 80000 : cells <= 2500 ? 200000 : 60000;
  const budget = Math.min(ownCap, Math.max(0, shared.cap - shared.used));
  const work = { n: 0 };
  const grid = new Int8Array(cells);
  let st = propagate(puz, grid, work);
  if (st === 'solved') { shared.used += work.n; return { grid, solved: true }; }
  if (st === 'stuck' && countUnknown(grid) <= 2500) {
    st = probe(puz, grid, work, work.n + budget);
    if (st === 'solved') { shared.used += work.n; return { grid, solved: true }; }
  }
  shared.used += work.n;
  if (budget <= 0 || st === 'contra') return { grid, solved: false };
  const r = search(puz, grid, budget, 2500);
  shared.used += r.work;
  if (r.grid) return { grid: r.grid, solved: true };
  return { grid, solved: false };
}

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const parts = lines[0].split(' ');
  const W = Number(parts[0]);
  const H = Number(parts[1]);
  const parse = (s) => (s === '0' ? [] : s.split(' ').map(Number));
  const rows = lines.slice(1, 1 + H).map(parse);
  const cols = lines.slice(1 + H, 1 + H + W).map(parse);
  return { width: W, height: H, rows, cols };
}

function gridText(puz, grid) {
  const W = puz.width;
  const H = puz.height;
  const rows = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === F ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

const IN = process.env.MAKEFUN_INPUT_DIR || '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR || '/output';
// Whole-set work cap (line solves): keeps the run far inside the 60s wall.
const shared = { cap: 320000, used: 0 };
for (const id of readdirSync(IN).sort()) {
  const puz = readPuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8'));
  const { grid } = solvePuzzle(puz, shared);
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), gridText(puz, grid));
}
