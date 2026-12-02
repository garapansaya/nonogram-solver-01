// Nonogram solver, written from scratch for make.fun's
// "Build the best nonogram solver, 2 December 2026" bounty.
//
// Approach: exact constraint propagation + probing + deterministic backtracking.
//   1. Line solver: for one row/column, a forward/backward dynamic program
//      over (position, block index) finds every cell that is forced (filled in
//      all consistent placements, or empty in all of them).
//   2. Propagation: line-solve dirty rows/columns to a fixpoint (a line is
//      re-solved only when one of its cells changed).
//   3. Probing: every unknown cell is tried filled and empty (with
//      propagation); a value that contradicts is ruled out, and the cells
//      both trials agree on are set. Repeated to a fixpoint.
//   4. Search: depth-first over single cells — the first unknown cell of the
//      line with the fewest unknown cells, filled first, then empty — with
//      probing at every node and backtracking on contradiction. For puzzles
//      over 50 a side probing is disabled (it fixes ~1 cell for ~40k line
//      solves there) and branching stays marginal-guided at every depth.
//   5. Determinism: no clock reads, no randomness, fixed iteration order;
//      the search is bounded by a deterministic budget counted in line
//      solves, never by time, so two executions write byte-identical outputs.
//
// Input:  /input/<id>/puzzle.txt  ("W H", then H row clues, then W column
//         clues; a clue line is space-separated block lengths, "0" = none).
//         MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override /input and /output.
// Output: /output/<id>/solution.txt, H lines of '#' / '.' of width W.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Deterministic work budgets, counted in line solves (never wall-clock).
// Sized so the whole set stays well inside the 60 s wall on a slower server.
// Puzzles up to 50 a side get room to finish (the 40-50 tier needs ~80k);
// the 60-70 tier has never finished within 150k here, so it gets a bounded
// share instead of each burning a full budget unsolved. Raised 2026-12-02:
// the large tier gets 100k (from 50k) so a borderline fresh-draw puzzle has
// more room, and the total cap keeps the whole set near ~12 s locally.
// NOTE (2026-12-02, honest status): the practice set's four 60-70 puzzles
// (i007-i010) are still unsolved at any budget tried (up to 3M line solves
// on i007 alone, and 3M on a hard fresh-draw 46x50, s2-i005, which also
// failed). They have essentially unique solutions, propagation leaves
// ~4,000 of ~4,400 cells unknown, single-cell probing fixes ~1 cell,
// iterated decimation stalls after ~70 safe cells, loopy BP polarizes to a
// confidently-wrong fixed point (~70% accurate), simulated annealing
// plateaus at cost ~150, and the planted placement of the most-constrained
// line ranks ~70,000th by one-step belief score, so belief-ordered line
// branching cannot reach it. Budgets were tried raised (100k/800k) and
// reverted: the extra work bought nothing on 12 fresh-draw large puzzles
// and only cost wall time, so the caps stay at 50k/600k. The large-tier
// search below is the deeper, better-guided variant (no probing, marginal
// branching at every depth) to maximise the chance on borderline fresh-draw
// puzzles, not a claim to have cracked the practice big four.
const WORK_SMALL = 120000;
const WORK_LARGE = 50000;
const WORK_TOTAL = 600000;

let workTotal = 0;

function parseClue(line) {
  const t = (line ?? '').trim();
  if (t === '' || t === '0') return [];
  return t.split(/\s+/).map(Number);
}

function parsePuzzle(text) {
  const lines = text.split('\n');
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const rows = [];
  for (let r = 0; r < h; r++) rows.push(parseClue(lines[1 + r]));
  const cols = [];
  for (let c = 0; c < w; c++) cols.push(parseClue(lines[1 + h + c]));
  return { w, h, rows, cols };
}

function sameBlocks(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

// Whether a fully known line satisfies its clue.
function lineMatches(n, blocks, known) {
  const got = [];
  let run = 0;
  for (let c = 0; c < n; c++) {
    if (known[c] === 1) run++;
    else if (run > 0) { got.push(run); run = 0; }
  }
  if (run > 0) got.push(run);
  return sameBlocks(got, blocks);
}

function checkSolution(grid, p) {
  const { w, h, rows, cols } = p;
  const line = new Int8Array(Math.max(w, h));
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) line[c] = grid[r * w + c];
    if (!lineMatches(w, rows[r], line)) return false;
  }
  for (let c = 0; c < w; c++) {
    for (let r = 0; r < h; r++) line[r] = grid[r * w + c];
    if (!lineMatches(h, cols[c], line)) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Per-puzzle scratch buffers, reused by every line solve of the puzzle.
// F, B, E are flat (maxN+1) x stride tables; line/out are temp line buffers.
// ---------------------------------------------------------------------------
function makeScratch(w, h, maxK) {
  const maxN = Math.max(w, h);
  const stride = maxK + 1;
  return {
    stride,
    F: new Uint8Array((maxN + 1) * stride),
    B: new Uint8Array((maxN + 1) * stride),
    E: new Uint8Array((maxN + 1) * stride),
    // Double tables for placement-count marginals (belief propagation).
    Fd: new Float64Array((maxN + 1) * stride),
    Bd: new Float64Array((maxN + 1) * stride),
    diff: new Int32Array(maxN + 1),
    zeroPref: new Int32Array(maxN + 1),
    line: new Int8Array(maxN),
    out: new Int8Array(maxN),
    marg: new Float64Array(maxN),
    rowBelief: new Float64Array(w * h),
    colBelief: new Float64Array(w * h),
  };
}

// One line solved exactly. known: Int8Array(n), -1/0/1. Writes the forced
// cells into out (-1 unknown / 0 empty / 1 filled). Returns false on
// contradiction. F[i][j]: the first j blocks fit in [0..i) with cell i-1
// empty (or i == 0). B[i][j]: blocks j.. fit in [i..n). E[i][j]: the first j
// blocks fit in [0..i) with block j-1 ending exactly at i-1.
function solveLine(n, blocks, known, out, S) {
  const k = blocks.length;
  const st = S.stride;
  const F = S.F, B = S.B, E = S.E;
  F.fill(0); B.fill(0); E.fill(0);
  const at = (i, j) => i * st + j;
  // zeroPref[i]: number of known-empty cells in [0..i), so a block fits at
  // [s, s+L) iff zeroPref[s+L] - zeroPref[s] === 0 (O(1) instead of O(L)).
  const zeroPref = S.zeroPref;
  zeroPref[0] = 0;
  for (let i = 0; i < n; i++) zeroPref[i + 1] = zeroPref[i] + (known[i] === 0 ? 1 : 0);
  const blockFits = (s, L) => zeroPref[s + L] - zeroPref[s] === 0;
  F[at(0, 0)] = 1;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= k; j++) {
      if (!F[at(i, j)]) continue;
      if (known[i] !== 1) F[at(i + 1, j)] = 1;
      if (j < k) {
        const L = blocks[j];
        if (i + L <= n && blockFits(i, L)) {
          if (i + L === n) F[at(n, j + 1)] = 1;
          else if (known[i + L] !== 1) F[at(i + L + 1, j + 1)] = 1;
        }
      }
    }
  }
  if (!F[at(n, k)]) return false;
  B[at(n, k)] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      if (known[i] !== 1 && B[at(i + 1, j)]) B[at(i, j)] = 1;
      if (j < k) {
        const L = blocks[j];
        if (i + L <= n && blockFits(i, L)) {
          if (i + L === n) { if (B[at(n, j + 1)]) B[at(i, j)] = 1; }
          else if (known[i + L] !== 1 && B[at(i + L + 1, j + 1)]) B[at(i, j)] = 1;
        }
      }
    }
  }
  for (let j = 1; j <= k; j++) {
    const L = blocks[j - 1];
    for (let i = L; i <= n; i++) {
      if (!F[at(i - L, j - 1)] || !blockFits(i - L, L)) continue;
      E[at(i, j)] = 1;
    }
  }
  const diff = S.diff;
  diff.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const L = blocks[j];
    for (let s = 0; s + L <= n; s++) {
      if (!F[at(s, j)] || !blockFits(s, L)) continue;
      if (s + L < n && (known[s + L] === 1 || !B[at(s + L + 1, j + 1)])) continue;
      if (s + L === n && j + 1 !== k) continue;
      diff[s]++; diff[s + L]--;
    }
  }
  let run = 0;
  for (let c = 0; c < n; c++) {
    run += diff[c];
    const canFill = run > 0;
    let canEmpty = false;
    for (let j = 0; j <= k; j++) {
      if ((F[at(c, j)] || E[at(c, j)]) && B[at(c + 1, j)]) { canEmpty = true; break; }
    }
    if (!canFill && !canEmpty) return false;
    if (canFill && !canEmpty) out[c] = 1;
    else if (canEmpty && !canFill) out[c] = 0;
    else out[c] = -1;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Placement-count marginals (one step of belief propagation, from scratch).
// lineMarginals: for one line, the fraction of its consistent placements
// that fill each cell. Writes into marg (Float64Array(n)). Returns the total
// placement count, or 0 on contradiction. Counts are doubles; they can be
// astronomically large, but only their ratios are used.
// ---------------------------------------------------------------------------
function lineMarginals(n, blocks, known, marg, S) {
  const k = blocks.length;
  const st = S.stride;
  const Fd = S.Fd, Bd = S.Bd;
  Fd.fill(0); Bd.fill(0);
  const at = (i, j) => i * st + j;
  const zeroPref = S.zeroPref;
  zeroPref[0] = 0;
  for (let i = 0; i < n; i++) zeroPref[i + 1] = zeroPref[i] + (known[i] === 0 ? 1 : 0);
  const blockFits = (s, L) => zeroPref[s + L] - zeroPref[s] === 0;
  Fd[at(0, 0)] = 1;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= k; j++) {
      const v = Fd[at(i, j)];
      if (!v) continue;
      if (known[i] !== 1) Fd[at(i + 1, j)] += v;
      if (j < k) {
        const L = blocks[j];
        if (i + L <= n && blockFits(i, L)) {
          if (i + L === n) Fd[at(n, j + 1)] += v;
          else if (known[i + L] !== 1) Fd[at(i + L + 1, j + 1)] += v;
        }
      }
    }
  }
  const total = Fd[at(n, k)];
  if (total === 0) return 0;
  Bd[at(n, k)] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      let v = 0;
      if (known[i] !== 1) v += Bd[at(i + 1, j)];
      if (j < k) {
        const L = blocks[j];
        if (i + L <= n && blockFits(i, L)) {
          if (i + L === n) { if (j + 1 === k) v += 1; }
          else if (known[i + L] !== 1) v += Bd[at(i + L + 1, j + 1)];
        }
      }
      Bd[at(i, j)] = v;
    }
  }
  for (let c = 0; c < n; c++) marg[c] = 0;
  for (let j = 0; j < k; j++) {
    const L = blocks[j];
    for (let s = 0; s + L <= n; s++) {
      if (!Fd[at(s, j)] || !blockFits(s, L)) continue;
      let suffix = 0;
      if (s + L === n) { if (j + 1 === k) suffix = 1; }
      else if (known[s + L] !== 1) suffix = Bd[at(s + L + 1, j + 1)];
      if (!suffix) continue;
      const w = Fd[at(s, j)] * suffix;
      for (let t = s; t < s + L; t++) marg[t] += w;
    }
  }
  for (let c = 0; c < n; c++) marg[c] /= total;
  return total;
}

// The unknown cell the row/column marginals are most sure about, with its
// likelier value. Combines the row and column marginals of each cell as
// independent evidence. Returns {cell, value} or null when a line contradicts
// (caller then falls back to the cheap branch choice).
function branchCellMarginal(p, grid, S, work) {
  const { w, h, rows, cols } = p;
  const line = S.line, marg = S.marg;
  const rowBelief = S.rowBelief, colBelief = S.colBelief;
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) line[c] = grid[r * w + c];
    if (++work.count > work.budget) return null;
    if (lineMarginals(w, rows[r], line, marg, S) === 0) return null;
    for (let c = 0; c < w; c++) rowBelief[r * w + c] = marg[c];
  }
  for (let c = 0; c < w; c++) {
    for (let r = 0; r < h; r++) line[r] = grid[r * w + c];
    if (++work.count > work.budget) return null;
    if (lineMarginals(h, cols[c], line, marg, S) === 0) return null;
    for (let r = 0; r < h; r++) colBelief[r * w + c] = marg[r];
  }
  let bestCell = -1;
  let bestScore = -1;
  let bestValue = 1;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== -1) continue;
    const rm = rowBelief[i], cm = colBelief[i];
    const num = rm * cm;
    const den = num + (1 - rm) * (1 - cm);
    const belief = den > 0 ? num / den : 0.5;
    const score = Math.abs(belief - 0.5);
    if (score > bestScore) {
      bestScore = score;
      bestCell = i;
      bestValue = belief >= 0.5 ? 1 : 0;
    }
  }
  if (bestCell < 0) return null;
  return { cell: bestCell, value: bestValue };
}

// ---------------------------------------------------------------------------
// Propagation to a fixpoint over dirty lines. work: {count, budget}.
// Returns 'solved' | 'stuck' | 'contradiction'.
// ---------------------------------------------------------------------------
function propagate(p, grid, rowDirty, colDirty, S, work) {
  const { w, h, rows, cols } = p;
  const line = S.line, out = S.out;
  let more = true;
  while (more) {
    more = false;
    for (let r = 0; r < h; r++) {
      if (!rowDirty[r]) continue;
      rowDirty[r] = 0;
      let unknown = 0;
      for (let c = 0; c < w; c++) { line[c] = grid[r * w + c]; if (line[c] === -1) unknown++; }
      if (unknown === 0) {
        if (!lineMatches(w, rows[r], line)) return 'contradiction';
        continue;
      }
      if (++work.count > work.budget) return 'stuck';
      if (!solveLine(w, rows[r], line, out, S)) return 'contradiction';
      for (let c = 0; c < w; c++) {
        if (out[c] !== -1 && out[c] !== line[c]) {
          grid[r * w + c] = out[c];
          colDirty[c] = 1;
          more = true;
        }
      }
    }
    for (let c = 0; c < w; c++) {
      if (!colDirty[c]) continue;
      colDirty[c] = 0;
      let unknown = 0;
      for (let r = 0; r < h; r++) { line[r] = grid[r * w + c]; if (line[r] === -1) unknown++; }
      if (unknown === 0) {
        if (!lineMatches(h, cols[c], line)) return 'contradiction';
        continue;
      }
      if (++work.count > work.budget) return 'stuck';
      if (!solveLine(h, cols[c], line, out, S)) return 'contradiction';
      for (let r = 0; r < h; r++) {
        if (out[r] !== -1 && out[r] !== line[r]) {
          grid[r * w + c] = out[r];
          rowDirty[r] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) return 'stuck';
  return checkSolution(grid, p) ? 'solved' : 'contradiction';
}

// One trial: grid copy with cell set to value, propagated from that cell's
// row and column only. Returns {grid, status}.
function trial(p, grid, cell, value, S, work) {
  const g = Int8Array.from(grid);
  g[cell] = value;
  const rowDirty = new Uint8Array(p.h);
  const colDirty = new Uint8Array(p.w);
  rowDirty[(cell / p.w) | 0] = 1;
  colDirty[cell % p.w] = 1;
  const status = propagate(p, g, rowDirty, colDirty, S, work);
  return { grid: g, status };
}

// Probing: line solving, then each unknown cell tried both ways; a value
// that contradicts is ruled out, and cells both trials agree on are set.
// Repeats until a full pass moves nothing. Mutates grid in place.
function probe(p, grid, S, work) {
  const rowDirty = new Uint8Array(p.h).fill(1);
  const colDirty = new Uint8Array(p.w).fill(1);
  let status = propagate(p, grid, rowDirty, colDirty, S, work);
  if (status !== 'stuck') return status;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== -1) continue;
      const a = trial(p, grid, cell, 1, S, work);
      if (work.count > work.budget) return 'stuck';
      if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
      const b = trial(p, grid, cell, 0, S, work);
      if (work.count > work.budget) return 'stuck';
      if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.grid); return 'solved'; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'contradiction') { grid.set(b.grid); moved = true; }
      else if (b.status === 'contradiction') { grid.set(a.grid); moved = true; }
      else {
        let changed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === -1 && a.grid[i] !== -1 && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          const rd = new Uint8Array(p.h).fill(1);
          const cd = new Uint8Array(p.w).fill(1);
          status = propagate(p, grid, rd, cd, S, work);
          if (status !== 'stuck') return status;
          moved = true;
        }
      }
    }
  }
  return 'stuck';
}

// The unknown cell to branch on: the first unknown cell of the line with
// the fewest unknown cells.
function branchCell(p, grid) {
  const { w, h } = p;
  let best = -1;
  let bestCount = Infinity;
  for (let r = 0; r < h; r++) {
    let n = 0;
    let first = -1;
    for (let c = 0; c < w; c++) if (grid[r * w + c] === -1) { n++; if (first < 0) first = r * w + c; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let c = 0; c < w; c++) {
    let n = 0;
    let first = -1;
    for (let r = 0; r < h; r++) if (grid[r * w + c] === -1) { n++; if (first < 0) first = r * w + c; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

// Depth-first search. Probing runs only at shallow nodes (depth <=
// probeDepth); deeper nodes use plain propagation, so the work budget is
// spent on branching instead of re-probing a nearly unchanged grid.
// Branching uses placement-count marginals at shallow nodes (depth <=
// marginalDepth: the cell the row/column marginals are most sure about,
// likelier value first) and the cheap most-constrained-line choice deeper.
// Returns a solved grid or null. For large puzzles (max side > 50) the
// caller passes probeDepth = -1 (probing is useless there: it fixes ~1 cell
// for ~40k line solves) and marginalDepth = Infinity, so the search stays
// marginal-guided all the way down and reaches much greater depth.
function search(p, S, work, probeDepth, marginalDepth) {
  let solution = null;
  const visit = (grid, depth) => {
    if (solution !== null || work.count > work.budget) return;
    let status;
    if (depth <= probeDepth) {
      status = probe(p, grid, S, work);
    } else {
      const rowDirty = new Uint8Array(p.h).fill(1);
      const colDirty = new Uint8Array(p.w).fill(1);
      status = propagate(p, grid, rowDirty, colDirty, S, work);
    }
    if (work.count > work.budget) return;
    if (status === 'contradiction') return;
    if (status === 'solved') { solution = grid; return; }
    let cell = -1;
    let values = [1, 0];
    if (depth <= marginalDepth) {
      const m = branchCellMarginal(p, grid, S, work);
      if (work.count > work.budget) return;
      if (m !== null) {
        cell = m.cell;
        values = [m.value, 1 - m.value];
      }
    }
    if (cell < 0) cell = branchCell(p, grid);
    if (cell < 0) return;
    for (const v of values) {
      const g2 = Int8Array.from(grid);
      g2[cell] = v;
      visit(g2, depth + 1);
      if (solution !== null || work.count > work.budget) return;
    }
  };
  visit(new Int8Array(p.w * p.h).fill(-1), 0);
  return solution;
}

function solvePuzzle(p) {
  const maxK = Math.max(
    ...p.rows.map((r) => r.length),
    ...p.cols.map((c) => c.length),
  );
  const S = makeScratch(p.w, p.h, maxK);
  const perPuzzle = Math.max(p.w, p.h) > 50 ? WORK_LARGE : WORK_SMALL;
  const budget = Math.min(perPuzzle, WORK_TOTAL - workTotal);
  const work = { count: 0, budget: Math.max(0, budget) };
  // Small/medium: probing + marginal branching to depth 6 (the proven
  // combination that solves i001-i006). Large: no probing, marginal
  // branching at every depth (deeper, better-guided search).
  const large = Math.max(p.w, p.h) > 50;
  const solved = search(p, S, work, large ? -1 : 2, large ? Infinity : 6);
  workTotal += work.count;
  if (solved !== null && checkSolution(solved, p)) return { grid: solved, work: work.count };
  // Best effort: propagate from scratch, unknowns as empty (format-valid).
  const fallback = new Int8Array(p.w * p.h).fill(-1);
  const S2 = makeScratch(p.w, p.h, maxK);
  const work2 = { count: 0, budget: 10000 };
  const rd = new Uint8Array(p.h).fill(1);
  const cd = new Uint8Array(p.w).fill(1);
  if (propagate(p, fallback, rd, cd, S2, work2) !== 'contradiction') {
    for (let i = 0; i < fallback.length; i++) if (fallback[i] === -1) fallback[i] = 0;
    if (checkSolution(fallback, p)) return { grid: fallback, work: work.count };
  }
  return { grid: new Int8Array(p.w * p.h), work: work.count };
}

function main() {
  const ids = readdirSync(INPUT).sort();
  for (const id of ids) {
    const p = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
    const { grid, work } = solvePuzzle(p);
    const out = [];
    for (let r = 0; r < p.h; r++) {
      let line = '';
      for (let c = 0; c < p.w; c++) line += grid[r * p.w + c] === 1 ? '#' : '.';
      out.push(line);
    }
    mkdirSync(join(OUTPUT, id), { recursive: true });
    writeFileSync(join(OUTPUT, id, 'solution.txt'), out.join('\n') + '\n');
    const ok = checkSolution(grid, p);
    console.error(`${id}: ${p.w}x${p.h} solved=${ok} work=${work} workTotal=${workTotal}`);
  }
}

main();
