// Rubik's Cube solver for make.fun "Build the best Rubik's Cube solver, 6 December 2026"
// (rubiks-cube-solver-01-run-20261206).
//
// Algorithm: Kociemba two-phase search, strengthened:
//   * phase 1 brings the cube into the subgroup G1 (corner twist 0, edge flip 0,
//     slice edges in the slice) guided by three BFS pruning tables
//     (twist x slice, flip x slice, twist x flip), the exact phase-1 distance
//     table (depth <= 7) as a child lower bound, and a (cornerPerm x slice)
//     projection bound on the total remaining moves;
//   * phase 2 solves inside G1 with the 10 subgroup moves, guided by two BFS
//     pruning tables (cornerPerm x slicePerm, edgePerm x slicePerm);
//   * two phase-1 engines search for strictly shorter totals: complete
//     enumeration per phase-1 depth (immediate exact-bound phase-2 attempts
//     tighten the total mid-enumeration, then slack rounds), and a
//     meet-in-the-middle search against the exact phase-1 distance table that
//     enumerates canonical shortest paths to G1 with half its budget reserved
//     for phase-2 completions;
//   * improvement search runs on transformed cubes — the inverse cube and
//     whole-cube rotations that change the subgroup axis. A complete
//     enumeration proof depends only on the axis and inversion, so one
//     representative frame per (axis, invert) pair is searched and proofs,
//     including partial per-depth completions, transfer across orientations;
//   * the 10 cubes of a set share one global node budget in phases:
//     breadth first (every (cube, axis) pair enumerates phase-1 levels to
//     depth 11, then depth 12 where the smallest phase-1+phase-2 bound
//     seen leaves two or more moves on the table), then depth-13 and
//     selective depth-14 attempts on the highest-potential pairs, and a
//     meet-in-the-middle diversity tail; cubes stop at 14 moves (par is
//     at least 14). Budgets are node counts only — the wall clock is
//     never read, so reruns are byte-identical;
//   * every accepted solution is canonicalized and verified on the cubie
//     model before use.
//
// All move and pruning tables are generated at start-up into typed arrays;
// the repository ships no lookup tables. Node 22, erasable TypeScript only.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

// ---------------------------------------------------------------------------
// Cubie model. Corner slots: URF UFL ULB UBR DFR DLF DBL DRB (0..7).
// Edge slots: UR UF UL UB DR DF DL DB FR FL BL BR (0..11).
// A move is face * 3 + power, face in U R F D L B (0..5), power 0 = quarter,
// 1 = half, 2 = counter-quarter. Multiplying cube C by move M gives
// cp'[to] = cp[M.cp[to]], co'[to] = (co[M.cp[to]] + M.co[to]) mod 3, likewise
// for edges mod 2. This is the standard Kociemba/cubejs convention.
// ---------------------------------------------------------------------------

const FACE_NAMES = 'URFDLB';

// The six clockwise quarter turns as cubie permutations + orientation deltas.
const QUARTER = [
  // U
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // R
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // F
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  // D
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // L
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // B
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

// All 18 moves as cubie transforms, built by composing quarter turns.
const MOVES = [];
for (let f = 0; f < 6; f++) {
  let cur = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
  for (let p = 0; p < 3; p++) {
    cur = compose(cur, QUARTER[f]);
    MOVES.push(cur);
  }
}

function compose(a, b) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let to = 0; to < 8; to++) { const from = b.cp[to]; cp[to] = a.cp[from]; co[to] = (a.co[from] + b.co[to]) % 3; }
  for (let to = 0; to < 12; to++) { const from = b.ep[to]; ep[to] = a.ep[from]; eo[to] = (a.eo[from] + b.eo[to]) % 2; }
  return { cp, co, ep, eo };
}

// Cube state held in four typed arrays inside one object.
function solvedCube() {
  return {
    cp: new Uint8Array([0, 1, 2, 3, 4, 5, 6, 7]),
    co: new Uint8Array(8),
    ep: new Uint8Array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
    eo: new Uint8Array(12),
  };
}

function cloneCube(c) {
  return { cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() };
}

const _tcp = new Uint8Array(8), _tco = new Uint8Array(8), _tep = new Uint8Array(12), _teo = new Uint8Array(12);

function applyMove(c, m) {
  const t = MOVES[m];
  for (let to = 0; to < 8; to++) { const from = t.cp[to]; _tcp[to] = c.cp[from]; _tco[to] = (c.co[from] + t.co[to]) % 3; }
  for (let to = 0; to < 12; to++) { const from = t.ep[to]; _tep[to] = c.ep[from]; _teo[to] = (c.eo[from] + t.eo[to]) % 2; }
  c.cp.set(_tcp); c.co.set(_tco); c.ep.set(_tep); c.eo.set(_teo);
}

function inverseMove(m) {
  return ((m / 3) | 0) * 3 + (2 - (m % 3));
}

function applyMoves(c, moves) {
  for (const m of moves) applyMove(c, m);
  return c;
}

function isSolved(c) {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

// Inverse cube: the state whose solution, inverted, solves the original.
function invertCube(c) {
  const inv = solvedCube();
  for (let i = 0; i < 8; i++) { inv.cp[c.cp[i]] = i; inv.co[c.cp[i]] = (3 - c.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { inv.ep[c.ep[i]] = i; inv.eo[c.ep[i]] = c.eo[i]; }
  return inv;
}

function invertMoves(moves) {
  const out = [];
  for (let i = moves.length - 1; i >= 0; i--) {
    const m = moves[i];
    out.push(((m / 3) | 0) * 3 + (2 - (m % 3)));
  }
  return out;
}

// ---------------------------------------------------------------------------
// Facelet string <-> cubie. Facelet order: U1..U9 R1..R9 F1..F9 D1..D9
// L1..L9 B1..B9, row by row seen from outside, F at the bottom of U's
// picture and at the top of D's (Kociemba's order).
// ---------------------------------------------------------------------------

const CORNER_FACELETS = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FACELETS = [
  [5, 10], [7, 19], [3, 37], [1, 46],
  [32, 16], [28, 25], [30, 43], [34, 52],
  [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_COLORS = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLORS = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

function cubeFromFacelets(s) {
  const c = solvedCube();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELETS[i][ori]] !== 'U' && s[CORNER_FACELETS[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const a = s[CORNER_FACELETS[i][ori]];
    const b = s[CORNER_FACELETS[i][(ori + 1) % 3]];
    const d = s[CORNER_FACELETS[i][(ori + 2) % 3]];
    let j = -1;
    for (let k = 0; k < 8; k++) if (CORNER_COLORS[k][0] === a && CORNER_COLORS[k][1] === b && CORNER_COLORS[k][2] === d) { j = k; break; }
    if (j < 0) return null;
    c.cp[i] = j;
    c.co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELETS[i][0]];
    const b = s[EDGE_FACELETS[i][1]];
    let j = -1, o = 0;
    for (let k = 0; k < 12; k++) {
      if (EDGE_COLORS[k][0] === a && EDGE_COLORS[k][1] === b) { j = k; o = 0; break; }
      if (EDGE_COLORS[k][0] === b && EDGE_COLORS[k][1] === a) { j = k; o = 1; break; }
    }
    if (j < 0) return null;
    c.ep[i] = j;
    c.eo[i] = o;
  }
  return c;
}

function cubeToFacelets(c) {
  const out = new Array(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACE_NAMES[i];
  for (let i = 0; i < 8; i++) for (let n = 0; n < 3; n++) out[CORNER_FACELETS[i][(n + c.co[i]) % 3]] = CORNER_COLORS[c.cp[i]][n];
  for (let i = 0; i < 12; i++) for (let n = 0; n < 2; n++) out[EDGE_FACELETS[i][(n + c.eo[i]) % 2]] = EDGE_COLORS[c.ep[i]][n];
  return out.join('');
}

// ---------------------------------------------------------------------------
// Coordinates.
// Phase 1: twist 0..2186, flip 0..2047, slice combination 0..494
// (positions of the four slice edges FR FL BL BR among the 12 edge slots).
// Phase 2: corner permutation 0..40319, UD edge permutation 0..40319,
// slice-edge permutation 0..23.
// ---------------------------------------------------------------------------

function twistOf(co) {
  let t = 0;
  for (let i = 0; i < 7; i++) t = t * 3 + co[i];
  return t;
}

function flipOf(eo) {
  let f = 0;
  for (let i = 0; i < 11; i++) f = f * 2 + eo[i];
  return f;
}

const CNK = [];
for (let n = 0; n <= 12; n++) {
  CNK.push(new Array(13).fill(0));
  CNK[n][0] = 1;
  for (let k = 1; k <= n; k++) CNK[n][k] = (CNK[n - 1][k - 1] || 0) + (CNK[n - 1][k] || 0);
}

function sliceOf(ep) {
  // colex rank of the 4-subset of slots holding slice edges (values 8..11):
  // positions p0<p1<p2<p3 give C(p0,1)+C(p1,2)+C(p2,3)+C(p3,4), range 0..494
  let rank = 0, j = 0;
  for (let i = 0; i < 12; i++) {
    if (ep[i] >= 8) { rank += CNK[i][j + 1]; j++; }
  }
  return rank;
}

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];

function permRank(p, n) {
  let rank = 0;
  for (let i = 0; i < n; i++) {
    let smaller = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) smaller++;
    rank += smaller * FACT[n - 1 - i];
  }
  return rank;
}

function permUnrank(rank, n, base) {
  const avail = [];
  for (let i = 0; i < n; i++) avail.push(base + i);
  const out = [];
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const idx = (rank / f) | 0;
    rank -= idx * f;
    out.push(avail.splice(idx, 1)[0]);
  }
  return out;
}

function cornerPermOf(cp) { return permRank(cp, 8); }

function edgePermOf(ep) {
  // UD edges (values 0..7) in slots 0..7; valid inside G1
  const p = [];
  for (let i = 0; i < 8; i++) p.push(ep[i]);
  return permRank(p, 8);
}

function slicePermOf(ep) {
  const p = [];
  for (let i = 8; i < 12; i++) p.push(ep[i] - 8);
  return permRank(p, 4);
}

// Representative cubies for each coordinate value, used to build move tables.
function cubeForTwist(t) {
  const c = solvedCube();
  let sum = 0;
  for (let i = 6; i >= 0; i--) { c.co[i] = t % 3; sum += c.co[i]; t = (t / 3) | 0; }
  c.co[7] = (3 - (sum % 3)) % 3;
  return c;
}

function cubeForFlip(f) {
  const c = solvedCube();
  let sum = 0;
  for (let i = 10; i >= 0; i--) { c.eo[i] = f % 2; sum += c.eo[i]; f = (f / 2) | 0; }
  c.eo[11] = sum % 2;
  return c;
}

function cubeForSlice(s) {
  // unrank the 4-subset, place slice edges there in order, fill the rest
  const c = solvedCube();
  const chosen = [];
  let rem = s;
  for (let k = 4; k >= 1; k--) {
    let i = k - 1;
    while (CNK[i + 1][k] <= rem) i++;
    chosen.push(i);
    rem -= CNK[i][k];
  }
  chosen.reverse();
  const isSlice = new Array(12).fill(false);
  for (const p of chosen) isSlice[p] = true;
  let se = 8, ue = 0;
  for (let i = 0; i < 12; i++) c.ep[i] = isSlice[i] ? se++ : ue++;
  return c;
}

// ---------------------------------------------------------------------------
// Move tables and pruning tables, generated once at start-up.
// ---------------------------------------------------------------------------

const PHASE2_MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16]; // U U2 U' D D2 D' R2 L2 F2 B2

let twistMove, flipMove, sliceMove, cornerMove, edgeMove, slicePermMove;
let pruneTwistSlice, pruneFlipSlice, pruneTwistFlip, pruneCornerSlice, pruneEdgeSlice;
let lbTwistSlicePar, lbFlipSlicePar, lbTwistFlipPar;
let cornerMove18, cornerDist;
let distCornerSlice;
let p1Keys, p1Dist;
let SOLVED_SLICE;

function buildTables() {
  SOLVED_SLICE = sliceOf(solvedCube().ep);

  // Move tables are built with scratch arrays (no per-entry cube clones):
  // each coordinate's representative permutation/orientation is transformed
  // directly by the move's cubie mapping and re-ranked.
  const scratch8 = new Uint8Array(8);
  const scratch12 = new Uint8Array(12);
  twistMove = new Uint16Array(2187 * 18);
  for (let t = 0; t < 2187; t++) {
    const co = cubeForTwist(t).co;
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      for (let to = 0; to < 8; to++) scratch8[to] = (co[mv.cp[to]] + mv.co[to]) % 3;
      twistMove[t * 18 + m] = twistOf(scratch8);
    }
  }
  flipMove = new Uint16Array(2048 * 18);
  for (let f = 0; f < 2048; f++) {
    const eo = cubeForFlip(f).eo;
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      for (let to = 0; to < 12; to++) scratch12[to] = (eo[mv.ep[to]] + mv.eo[to]) % 2;
      flipMove[f * 18 + m] = flipOf(scratch12);
    }
  }
  sliceMove = new Uint16Array(495 * 18);
  for (let s = 0; s < 495; s++) {
    const ep = cubeForSlice(s).ep;
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      for (let to = 0; to < 12; to++) scratch12[to] = ep[mv.ep[to]];
      sliceMove[s * 18 + m] = sliceOf(scratch12);
    }
  }

  cornerMove18 = new Uint16Array(40320 * 18);
  for (let r = 0; r < 40320; r++) {
    const cp = permUnrank(r, 8, 0);
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      for (let to = 0; to < 8; to++) scratch8[to] = cp[mv.cp[to]];
      cornerMove18[r * 18 + m] = permRank(scratch8, 8);
    }
  }
  cornerMove = new Uint16Array(40320 * 10);
  for (let r = 0; r < 40320; r++) {
    for (let i = 0; i < 10; i++) cornerMove[r * 10 + i] = cornerMove18[r * 18 + PHASE2_MOVES[i]];
  }
  edgeMove = new Uint16Array(40320 * 10);
  for (let r = 0; r < 40320; r++) {
    const p = permUnrank(r, 8, 0);
    const ep = [p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], 8, 9, 10, 11];
    for (let i = 0; i < 10; i++) {
      const mv = MOVES[PHASE2_MOVES[i]];
      for (let to = 0; to < 12; to++) scratch12[to] = ep[mv.ep[to]];
      edgeMove[r * 10 + i] = permRank(scratch12, 8);
    }
  }
  slicePermMove = new Uint8Array(24 * 10);
  for (let r = 0; r < 24; r++) {
    const p = permUnrank(r, 4, 8);
    const ep = [0, 1, 2, 3, 4, 5, 6, 7, p[0], p[1], p[2], p[3]];
    for (let i = 0; i < 10; i++) {
      const mv = MOVES[PHASE2_MOVES[i]];
      for (let to = 0; to < 12; to++) scratch12[to] = ep[mv.ep[to]];
      slicePermMove[r * 10 + i] = slicePermOf(scratch12);
    }
  }

  pruneTwistSlice = bfsPair(2187, 495, twistMove, sliceMove, 0, SOLVED_SLICE, 18);
  pruneFlipSlice = bfsPair(2048, 495, flipMove, sliceMove, 0, SOLVED_SLICE, 18);
  pruneTwistFlip = bfsPair(2187, 2048, twistMove, flipMove, 0, 0, 18);
  pruneCornerSlice = bfsPair(40320, 24, cornerMove, slicePermMove, 0, 0, 10);
  pruneEdgeSlice = bfsPair(40320, 24, edgeMove, slicePermMove, 0, 0, 10);
  // Phase-1 bound tables indexed by (pair, edge parity). With both
  // parities accepted at the G1 goal, the parity-constrained distance
  // equals the plain pair distance (any plain path lifts to a parity path
  // ending at an accepted parity, and any parity path projects to a plain
  // path), so both parity slots hold the plain distance.
  lbTwistSlicePar = duplicateParity(pruneTwistSlice, 2187 * 495);
  lbFlipSlicePar = duplicateParity(pruneFlipSlice, 2048 * 495);
  lbTwistFlipPar = duplicateParity(pruneTwistFlip, 2187 * 2048);

  buildPhase1Table();

  cornerDist = new Uint8Array(40320).fill(255);
  {
    const queue = new Int32Array(40320);
    let head = 0, tail = 0;
    cornerDist[0] = 0;
    queue[tail++] = 0;
    while (head < tail) {
      const cur = queue[head++];
      const d = cornerDist[cur] + 1;
      for (let m = 0; m < 18; m++) {
        const nxt = cornerMove18[cur * 18 + m];
        if (cornerDist[nxt] === 255) {
          cornerDist[nxt] = d;
          queue[tail++] = nxt;
        }
      }
    }
  }

  // Projection bound over (cornerPerm, slice): BFS distance to (solved
  // corners, slice edges in the slice). Any solution projects to a path in
  // this graph, so the distance lower-bounds the total remaining moves; it
  // dominates cornerDist alone. The BFS stops at depth 7: every unreached
  // state is at distance 8 (only 20 states sit at distance 9), so filling
  // 8 keeps the bound valid and near-exact at a fraction of the build cost.
  distCornerSlice = new Uint8Array(40320 * 495).fill(255);
  {
    const dist = distCornerSlice;
    const cm = cornerMove18, sm = sliceMove;
    // One packed queue (index = cornerPerm * 495 + slice) keeps the build
    // transient at a single 80 MB buffer.
    const queue = new Int32Array(40320 * 495);
    let head = 0, tail = 0;
    dist[SOLVED_SLICE] = 0;
    queue[tail++] = SOLVED_SLICE;
    let levelEnd = tail;
    for (let depth = 0; depth < 7; depth++) {
      while (head < levelEnd) {
        const idx = queue[head++];
        const c = (idx / 495) | 0;
        const s = idx - c * 495;
        const cb = c * 18, sb = s * 18;
        for (let m = 0; m < 18; m++) {
          const nxt = cm[cb + m] * 495 + sm[sb + m];
          if (dist[nxt] === 255) {
            dist[nxt] = depth + 1;
            queue[tail++] = nxt;
          }
        }
      }
      levelEnd = tail;
    }
    for (let i = 0; i < dist.length; i++) if (dist[i] === 255) dist[i] = 8;
  }

}

// ---------------------------------------------------------------------------
// Phase-1 meet-in-the-middle table: exact phase-1 distance (<= 7) for every
// (twist, flip, slice) triple within 7 moves of G1. Keys are sorted for
// binary-search lookup; shortest paths are enumerated from the distances.
// Built level by level: children are radix-sorted and merged into the
// accumulated sorted key array in chunks (bounded memory).
// ---------------------------------------------------------------------------

function p1Key(t, f, s) {
  return (t * 2048 + f) * 495 + s;
}

function radixSortPairs(keys, moves, n, tmpKeys, tmpMoves) {
  const cnt = new Int32Array(65536);
  for (let i = 0; i < n; i++) cnt[keys[i] & 0xffff]++;
  let sum = 0;
  for (let i = 0; i < 65536; i++) { const c = cnt[i]; cnt[i] = sum; sum += c; }
  for (let i = 0; i < n; i++) {
    const pos = cnt[keys[i] & 0xffff]++;
    tmpKeys[pos] = keys[i];
    tmpMoves[pos] = moves[i];
  }
  cnt.fill(0);
  for (let i = 0; i < n; i++) cnt[(tmpKeys[i] >>> 16) & 0xffff]++;
  sum = 0;
  for (let i = 0; i < 65536; i++) { const c = cnt[i]; cnt[i] = sum; sum += c; }
  for (let i = 0; i < n; i++) {
    const pos = cnt[(tmpKeys[i] >>> 16) & 0xffff]++;
    keys[pos] = tmpKeys[i];
    moves[pos] = tmpMoves[i];
  }
}

function buildPhase1Table() {
  const goalKey = p1Key(0, 0, SOLVED_SLICE);
  // Accumulated sorted keys live in one growable buffer. Each chunk merge
  // shifts the accumulated run to the tail of the buffer (copyWithin) and
  // merges forward in place, so the build never holds two copies of the
  // table or a JS-array frontier (both previously pushed peak RSS over
  // the 512 MB budget).
  let accBuf = new Uint32Array(1024);
  let accDistBuf = new Uint8Array(1024);
  accBuf[0] = goalKey;
  accDistBuf[0] = 0;
  let accLen = 1;
  let frontier = new Uint32Array([goalKey]);
  const CHUNK = 125000;
  // Chunk scratch is allocated once and reused across chunks and levels:
  // repeated multi-megabyte allocations otherwise linger in RSS.
  const cKeys = new Uint32Array(CHUNK * 18);
  const cMoves = new Uint8Array(CHUNK * 18);
  const tKeys = new Uint32Array(CHUNK * 18);
  const tMoves = new Uint8Array(CHUNK * 18);
  // Next-frontier buffer, sized for the largest level (12.07M keys at
  // depth 7) and reused; the growth fallback below keeps it correct for
  // any level size.
  let nextBuf = new Uint32Array(13000000);
  for (let level = 1; level <= 7; level++) {
    let nextLen = 0;
    for (let start = 0; start < frontier.length; start += CHUNK) {
      const end = Math.min(frontier.length, start + CHUNK);
      const cn = (end - start) * 18;
      let ci = 0;
      for (let fi = start; fi < end; fi++) {
        const k = frontier[fi];
        const s = k % 495;
        const tf = (k - s) / 495;
        const f = tf % 2048;
        const t = (tf - f) / 2048;
        for (let m = 0; m < 18; m++) {
          cKeys[ci] = p1Key(twistMove[t * 18 + m], flipMove[f * 18 + m], sliceMove[s * 18 + m]);
          cMoves[ci] = inverseMove(m);
          ci++;
        }
      }
      radixSortPairs(cKeys, cMoves, cn, tKeys, tMoves);
      if (accBuf.length < accLen + cn) {
        const cap = accLen + cn;
        const nb = new Uint32Array(cap);
        nb.set(accBuf.subarray(0, accLen));
        const nd = new Uint8Array(cap);
        nd.set(accDistBuf.subarray(0, accLen));
        accBuf = nb;
        accDistBuf = nd;
      }
      // Merge chunk children into accumulated (both sorted by key). The
      // accumulated run moves to [cn, cn + accLen); the write index never
      // passes the accumulated read index, so the merge is safe in place.
      accBuf.copyWithin(cn, 0, accLen);
      accDistBuf.copyWithin(cn, 0, accLen);
      let ai = cn;
      const aEnd = cn + accLen;
      let bi = 0, mi = 0;
      while (ai < aEnd || bi < cn) {
        const ak = ai < aEnd ? accBuf[ai] : Infinity;
        const bk = bi < cn ? cKeys[bi] : Infinity;
        if (bk < ak) {
          const key = bk;
          while (bi < cn && cKeys[bi] === key) bi++;
          accBuf[mi] = key;
          accDistBuf[mi] = level;
          mi++;
          if (nextLen === nextBuf.length) {
            const nb = new Uint32Array(nextBuf.length + (nextBuf.length >> 1));
            nb.set(nextBuf);
            nextBuf = nb;
          }
          nextBuf[nextLen++] = key;
        } else if (ak < bk) {
          accBuf[mi] = ak;
          accDistBuf[mi] = accDistBuf[ai];
          mi++;
          ai++;
        } else {
          accBuf[mi] = ak;
          accDistBuf[mi] = accDistBuf[ai];
          while (bi < cn && cKeys[bi] === ak) bi++;
          mi++;
          ai++;
        }
      }
      accLen = mi;
    }
    frontier = nextBuf.slice(0, nextLen);
  }
  p1Keys = accBuf.subarray(0, accLen);
  p1Dist = accDistBuf.subarray(0, accLen);
  buildP1Offsets();
}

const _p1Cache = new Map();
let p1Offsets;

function buildP1Offsets() {
  p1Offsets = new Uint32Array(2187 * 2048 + 1);
  let idx = 0;
  for (let tf = 0; tf < 2187 * 2048; tf++) {
    p1Offsets[tf] = idx;
    const base = tf * 495;
    while (idx < p1Keys.length && p1Keys[idx] < base + 495) idx++;
  }
  p1Offsets[2187 * 2048] = idx;
}

function p1LookupRaw(key) {
  const tf = (key / 495) | 0;
  let lo = p1Offsets[tf];
  let hi = p1Offsets[tf + 1] - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const v = p1Keys[mid];
    if (v === key) return mid;
    if (v < key) lo = mid + 1;
    else hi = mid - 1;
  }
  return -1;
}

function p1Lookup(key) {
  const cached = _p1Cache.get(key);
  if (cached !== undefined) return cached;
  const result = p1LookupRaw(key);
  if (_p1Cache.size < 400000) _p1Cache.set(key, result);
  return result;
}

// Expand a plain pair-distance table into the (pair, parity) layout the
// search indexes by; both parity slots hold the plain distance (see the
// note in buildTables).
function duplicateParity(plain, n) {
  const out = new Uint8Array(n * 2);
  for (let i = 0; i < n; i++) {
    out[i * 2] = plain[i];
    out[i * 2 + 1] = plain[i];
  }
  return out;
}

// BFS distances over a coordinate pair. The queue carries both coordinates
// separately so the inner loop needs no division to decode a state.
function bfsPair(nA, nB, moveA, moveB, goalA, goalB, nMoves) {
  const dist = new Uint8Array(nA * nB).fill(255);
  const queueA = new Int32Array(nA * nB);
  const queueB = new Int32Array(nA * nB);
  let head = 0, tail = 0;
  dist[goalA * nB + goalB] = 0;
  queueA[tail] = goalA;
  queueB[tail] = goalB;
  tail++;
  while (head < tail) {
    const a = queueA[head];
    const b = queueB[head];
    head++;
    const d = dist[a * nB + b] + 1;
    const aBase = a * nMoves, bBase = b * nMoves;
    for (let m = 0; m < nMoves; m++) {
      const na = moveA[aBase + m];
      const nb = moveB[bBase + m];
      const nxt = na * nB + nb;
      if (dist[nxt] === 255) {
        dist[nxt] = d;
        queueA[tail] = na;
        queueB[tail] = nb;
        tail++;
      }
    }
  }
  return dist;
}

// ---------------------------------------------------------------------------
// Search. Move pruning: never the same face twice running; an opposite-face
// pair only in the order U D, R L, F B (face f may not follow face f + 3).
// Budgets are node counts only — the wall clock is never read.
// ---------------------------------------------------------------------------

function moveAllowed(face, prevFace) {
  if (face === prevFace) return false;
  if (prevFace === face + 3) return false;
  return true;
}

function parityOf(ep) {
  let inv = 0;
  for (let i = 0; i < 12; i++) for (let j = i + 1; j < 12; j++) if (ep[j] < ep[i]) inv++;
  return inv % 2;
}

function phase1LB(twist, flip, slice, par) {
  let m = lbTwistSlicePar[(twist * 495 + slice) * 2 + par];
  const b = lbFlipSlicePar[(flip * 495 + slice) * 2 + par];
  if (b > m) m = b;
  const c = lbTwistFlipPar[(twist * 2048 + flip) * 2 + par];
  if (c > m) m = c;
  return m;
}

// Strengthened phase-1 lower bound for a child state: the three pair bounds
// plus the exact table distance when the pair bound is <= 7 (a table miss
// proves the exact distance is at least 8). The exact distance is over all
// 18 moves, so it stays a valid bound under move-order pruning.
function phase1ChildLB(twist, flip, slice, par, needExact = true) {
  // The parity-expanded tables hold the plain pair distances in both slots
  // (see buildTables), so the plain tables are indexed directly.
  let lb = pruneTwistSlice[twist * 495 + slice];
  const b = pruneFlipSlice[flip * 495 + slice];
  if (b > lb) lb = b;
  const c = pruneTwistFlip[twist * 2048 + flip];
  if (c > lb) lb = c;
  if (needExact && lb <= 7) {
    const tf = twist * 2048 + flip;
    const key = tf * 495 + slice;
    let lo = p1Offsets[tf];
    let hi = p1Offsets[tf + 1] - 1;
    let found = -1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const v = p1Keys[mid];
      if (v === key) { found = mid; break; }
      if (v < key) lo = mid + 1;
      else hi = mid - 1;
    }
    lb = found >= 0 ? p1Dist[found] : 8;
  }
  return lb;
}

function phase2LB(corner, edge, slicePerm) {
  const a = pruneCornerSlice[corner * 24 + slicePerm];
  const b = pruneEdgeSlice[edge * 24 + slicePerm];
  return a > b ? a : b;
}

// Shared search state, reset per solve attempt.
const S = {
  nodes: 0,
  cap: 0,
  p1: [],        // phase-1 moves of the current path
  p2moves: [],   // phase-2 moves of the current path
  p2len: 0,
  onG1: null,    // handler(cubeInG1, p1Len, prevFace)
};

// Allowed moves per previous face (index prevFace + 1; prevFace -1 = start).
const ALLOWED1 = [];
const ALLOWED2 = [];
for (let prev = -1; prev < 6; prev++) {
  const a1 = [];
  for (let m = 0; m < 18; m++) if (moveAllowed((m / 3) | 0, prev)) a1.push(m);
  ALLOWED1.push(a1);
  const a2 = [];
  for (let i = 0; i < 10; i++) if (moveAllowed((PHASE2_MOVES[i] / 3) | 0, prev)) a2.push(i);
  ALLOWED2.push(a2);
}

// Static child-order buffers (per depth) keep the DFS allocation-free.
const _o1lb = new Int32Array(18 * 32);
const _o1m = new Int32Array(18 * 32);
const _o1t = new Int32Array(18 * 32);
const _o1f = new Int32Array(18 * 32);
const _o1s = new Int32Array(18 * 32);
const _o1c = new Int32Array(18 * 32);
const _o1p = new Int32Array(18 * 32);
const _o1ord = new Int32Array(18 * 32);
const _o1key = new Int32Array(18 * 32);
const _o1dcs = new Int32Array(18 * 32);
const _cnt = new Int32Array(32);

// Counting sort of _o1key[base..base+n) into _o1ord (indices by ascending key).
function countingOrder(base, n) {
  _cnt.fill(0);
  for (let k = 0; k < n; k++) _cnt[_o1key[base + k] > 31 ? 31 : _o1key[base + k]]++;
  let sum = 0;
  for (let v = 0; v < 32; v++) {
    const c = _cnt[v];
    _cnt[v] = sum;
    sum += c;
  }
  for (let k = 0; k < n; k++) {
    const v = _o1key[base + k] > 31 ? 31 : _o1key[base + k];
    _o1ord[base + _cnt[v]++] = k;
  }
}

// Permute only the edge permutation by move m (the search tracks every
// other coordinate through move tables; ep is needed at G1 states).
function permuteEp(ep, m) {
  const mep = MOVES[m].ep;
  for (let to = 0; to < 12; to++) _tep[to] = ep[mep[to]];
  ep.set(_tep);
}

// Reconstruct the edge permutation after a move path from the root ep.
// G1 states are far rarer than DFS nodes, so rebuilding ep only there is
// much cheaper than permuting it at every node.
const _epScratch = new Uint8Array(12);
function epAfterPaths(rootEp, pathA, lenA, pathB, lenB) {
  _epScratch.set(rootEp);
  for (let i = 0; i < lenA; i++) {
    const mep = MOVES[pathA[i]].ep;
    for (let to = 0; to < 12; to++) _tep[to] = _epScratch[mep[to]];
    _epScratch.set(_tep);
  }
  for (let i = 0; i < lenB; i++) {
    const mep = MOVES[pathB[i]].ep;
    for (let to = 0; to < 12; to++) _tep[to] = _epScratch[mep[to]];
    _epScratch.set(_tep);
  }
  return _epScratch;
}
const _o2lb = new Int32Array(10 * 32);
const _o2i = new Int32Array(10 * 32);
const _o2c = new Int32Array(10 * 32);
const _o2e = new Int32Array(10 * 32);
const _o2s = new Int32Array(10 * 32);

// Phase-2 DFS: find a completion of length <= bound, children ordered by
// ascending lower bound so short completions surface early. On success
// S.p2moves[0..S.p2len) holds the completion. Returns true on success.
function phase2DFS(corner, edge, slicePerm, depth, bound, prevFace) {
  if (corner === 0 && edge === 0 && slicePerm === 0) { S.p2len = depth; return true; }
  if (depth === bound) return false;
  if (++S.nodes > S.cap) return false;
  S.p2nodes = (S.p2nodes || 0) + 1;
  const allowed = ALLOWED2[prevFace + 1];
  const base = depth * 10;
  let n = 0;
  for (let k = 0; k < allowed.length; k++) {
    const i = allowed[k];
    const nc = cornerMove[corner * 10 + i];
    const ne = edgeMove[edge * 10 + i];
    const ns = slicePermMove[slicePerm * 10 + i];
    const lb = phase2LB(nc, ne, ns);
    if (depth + 1 + lb > bound) continue;
    _o2lb[base + n] = lb;
    _o2i[base + n] = i;
    _o2c[base + n] = nc;
    _o2e[base + n] = ne;
    _o2s[base + n] = ns;
    n++;
  }
  // insertion sort by lb (n <= 10)
  for (let a = 1; a < n; a++) {
    const lb = _o2lb[base + a], i = _o2i[base + a], c = _o2c[base + a], e = _o2e[base + a], s = _o2s[base + a];
    let b = a - 1;
    while (b >= 0 && _o2lb[base + b] > lb) {
      _o2lb[base + b + 1] = _o2lb[base + b];
      _o2i[base + b + 1] = _o2i[base + b];
      _o2c[base + b + 1] = _o2c[base + b];
      _o2e[base + b + 1] = _o2e[base + b];
      _o2s[base + b + 1] = _o2s[base + b];
      b--;
    }
    _o2lb[base + b + 1] = lb;
    _o2i[base + b + 1] = i;
    _o2c[base + b + 1] = c;
    _o2e[base + b + 1] = e;
    _o2s[base + b + 1] = s;
  }
  for (let k = 0; k < n; k++) {
    const i = _o2i[base + k];
    S.p2moves[depth] = PHASE2_MOVES[i];
    if (phase2DFS(_o2c[base + k], _o2e[base + k], _o2s[base + k], depth + 1, bound, (PHASE2_MOVES[i] / 3) | 0)) return true;
    if (S.nodes > S.cap) return false;
  }
  return false;
}

// Two-phase best search by phase-1 depth enumeration: phase-1 depth d1
// ascends from the phase-1 lower bound. Each level enumerates every G1
// state reachable in exactly d1 moves (DFS pruned by the phase-1 lower
// bound and the corner distance, children ordered by lower bound),
// deduplicates them, sorts by phase-2 lower bound, then runs phase-2
// completions in slack rounds; each improvement tightens the total limit.
// When all levels complete within the node cap, no solution below
// incumbentLen exists with a G1 entry at depth <= maxD1 (S.proven).
// Returns the best solution found strictly below incumbentLen, or null.
function searchEnum(cube, cap, incumbentLen, maxD1 = 12, minD1 = 0) {
  S.nodes = 0;
  S.cap = cap;
  S.minG1Total = Infinity;
  S.p1 = [];
  let best = null;
  let limit = incumbentLen - 1;
  const work = cloneCube(cube);
  const twist0 = twistOf(work.co);
  const flip0 = flipOf(work.eo);
  const slice0 = sliceOf(work.ep);
  const corner0 = cornerPermOf(work.cp);
  const par0 = parityOf(work.ep);
  const lb1 = phase1ChildLB(twist0, flip0, slice0, par0);
  let completedThrough = minD1 - 1;
  let states = [];
  const tM = twistMove, fM = flipMove, sM = sliceMove, cM = cornerMove18, dCS = distCornerSlice;
  const pTS = pruneTwistSlice, pFS = pruneFlipSlice, pTF = pruneTwistFlip;
  const pOff = p1Offsets, pKeys = p1Keys, pDist = p1Dist;

  const rootEp = work.ep.slice();
  function dfs(twist, flip, slice, cornerPerm, par, depth, d1, prevFace, lbKnown, dcsKnown) {
    if (depth === d1) {
      if (twist === 0 && flip === 0 && slice === SOLVED_SLICE) {
        S.nodes += 4; // ep reconstruction + rank computations below
        const epNow = epAfterPaths(rootEp, S.p1, d1, null, 0);
        const edge = edgePermOf(epNow);
        const slicePerm = slicePermOf(epNow);
        const lb2 = phase2LB(cornerPerm, edge, slicePerm);
        if (d1 + lb2 < S.minG1Total) S.minG1Total = d1 + lb2;
        if (d1 + lb2 <= limit) {
          // Immediate exact-bound phase-2 attempt: finding a solution here
          // tightens the limit mid-enumeration and prunes the rest of the
          // level. Failures are deferred to the slack rounds.
          S.p2moves = [];
          if (phase2DFS(cornerPerm, edge, slicePerm, 0, lb2, prevFace)) {
            best = S.p1.slice(0, d1).concat(S.p2moves.slice(0, S.p2len));
            limit = best.length - 1;
          } else {
            S.nodes += 6; // state object + path copy allocation
            states.push({ p1: S.p1.slice(0, d1), corner: cornerPerm, edge, slicePerm, lb2, prevFace });
          }
        }
      }
      return;
    }
    if (++S.nodes > S.cap) return;
    if (depth + dcsKnown > limit) return;
    if (depth + lbKnown > d1) return;
    const allowed = ALLOWED1[prevFace + 1];
    const base = depth * 18;
    let n = 0;
    const needExact = d1 - depth - 1 <= 7;
    for (let k = 0; k < allowed.length; k++) {
      const m = allowed[k];
      const nt = tM[twist * 18 + m];
      const nf = fM[flip * 18 + m];
      const ns = sM[slice * 18 + m];
      const nc = cM[cornerPerm * 18 + m];
      const dcs = dCS[nc * 495 + ns];
      if (depth + 1 + dcs > limit) continue;
      const npar = (m % 3 === 1) ? par : par ^ 1;
      let lb = pTS[nt * 495 + ns];
      if (depth + 1 + lb > d1) continue;
      const lbF = pFS[nf * 495 + ns];
      if (lbF > lb) {
        lb = lbF;
        if (depth + 1 + lb > d1) continue;
      }
      const lbTF = pTF[nt * 2048 + nf];
      if (lbTF > lb) {
        lb = lbTF;
        if (depth + 1 + lb > d1) continue;
      }
      if (needExact && lb <= 7) {
        const tf = nt * 2048 + nf;
        const key = tf * 495 + ns;
        const hi = pOff[tf + 1];
        let found = -1;
        for (let idx = pOff[tf]; idx < hi; idx++) {
          const v = pKeys[idx];
          if (v === key) { found = idx; break; }
          if (v > key) break;
        }
        lb = found >= 0 ? pDist[found] : 8;
      }
      if (depth + 1 + lb > d1) continue;
      _o1lb[base + n] = lb;
      _o1key[base + n] = lb > dcs ? lb : dcs;
      _o1dcs[base + n] = dcs;
      _o1m[base + n] = m;
      _o1t[base + n] = nt;
      _o1f[base + n] = nf;
      _o1s[base + n] = ns;
      _o1c[base + n] = nc;
      _o1p[base + n] = npar;
      n++;
    }
    countingOrder(base, n);
    for (let k = 0; k < n; k++) {
      const j = base + _o1ord[base + k];
      const m = _o1m[j];
      S.p1[depth] = m;
      dfs(_o1t[j], _o1f[j], _o1s[j], _o1c[j], _o1p[j], depth + 1, d1, (m / 3) | 0, _o1lb[j], _o1dcs[j]);
      if (S.nodes > S.cap) return;
    }
  }

  const topD1 = Math.min(maxD1, limit);
  for (let d1 = Math.max(lb1, minD1); d1 <= topD1; d1++) {
    states = [];
    dfs(twist0, flip0, slice0, corner0, par0, 0, d1, -1, lb1, distCornerSlice[corner0 * 495 + slice0]);
    if (S.nodes > S.cap && states.length === 0) break;
    const seen = new Set();
    const uniq = [];
    for (const st of states) {
      const key = ((st.corner * 40320 + st.edge) * 24 + st.slicePerm) * 7 + (st.prevFace + 1);
      if (seen.has(key)) continue;
      seen.add(key);
      uniq.push(st);
    }
    S.nodes += uniq.length * 5; // dedup set + sort overhead
    uniq.sort((a, b) => a.lb2 - b.lb2);
    const done = new Set();
    for (let slack = 0; slack <= 12; slack++) {
      if (S.quickMode && best && slack >= 1) break;
      let pending = false;
      for (let si = 0; si < uniq.length; si++) {
        if (done.has(si)) continue;
        const st = uniq[si];
        if (d1 + st.lb2 > limit) { done.add(si); continue; }
        const bound = Math.min(limit - d1, st.lb2 + slack);
        if (bound < st.lb2) { done.add(si); continue; }
        pending = true;
        S.p2moves = [];
        if (phase2DFS(st.corner, st.edge, st.slicePerm, 0, bound, st.prevFace)) {
          best = st.p1.concat(S.p2moves.slice(0, S.p2len));
          limit = best.length - 1;
          done.add(si);
        } else if (bound >= limit - d1) {
          done.add(si);
        }
        if (S.nodes > S.cap) break;
      }
      if (S.nodes > S.cap || !pending) break;
    }
    if (S.nodes > S.cap) break;
    // Level fully resolved: no solution <= limit enters G1 at this depth.
    // Later searches run at a limit no larger, so the level stays resolved.
    if (!S.quickMode) completedThrough = d1;
    if (S.quickMode && best) break;
    if (d1 + 1 > limit) break;
  }
  S.proven = S.nodes <= S.cap;
  S.completedThrough = S.proven ? maxD1 : completedThrough;
  return best;
}

// Two-phase best search, meet-in-the-middle phase 1: a DFS from the cube
// (depth <= maxD1 - 7) meets the precomputed phase-1 table (exact distance
// <= 7 to G1 per coordinate triple). Each meeting enumerates canonical
// shortest paths to G1 (capped per meeting); the resulting G1 states are
// deduplicated, sorted by phase-1 length + phase-2 lower bound, and
// phase-2 completions run in slack rounds (bound = lb2 + slack) so cheap
// states resolve first. The path cap makes this a strong heuristic rather
// than a complete proof (S.proven stays false). Returns the best solution
// found strictly below incumbentLen, or null.
function searchBest(cube, cap, incumbentLen, maxD1 = 12) {
  S.nodes = 0;
  S.minG1Total = Infinity;
  // Reserve half the budget for phase-2 completions: collection runs under
  // collectCap, then the cap rises to the full cap for the slack rounds.
  const collectCap = Math.floor(cap * 0.5);
  S.cap = collectCap;
  S.p1 = [];
  S.proven = false;
  let best = null;
  let limit = incumbentLen - 1;
  const work = cloneCube(cube);
  const aMax = Math.max(0, maxD1 - 7);
  const rootEp = work.ep.slice();
  const states = [];
  const seen = new Map();
  // Collect G1 states reached by shortest table paths from triple idx.
  // Instead of only the two stored paths, enumerate up to B_PATH_CAP
  // canonical shortest paths (each step moves to a triple whose exact
  // table distance is one smaller), which yields many more distinct G1
  // states for phase 2. Work is charged to S.nodes.
  const B_PATH_CAP = 16;
  function collectFromTable(idx, twist, flip, slice, cornerPerm, depth, prevFace) {
    const distB = p1Dist[idx];
    const d1 = depth + distB;
    if (d1 > maxD1 || d1 > limit) return;
    let found = 0;
    const bpath = [];
    function bdfs(t, f, s, cp, dist, pf) {
      if (found >= B_PATH_CAP || S.nodes > S.cap) return;
      if (dist === 0) {
        S.nodes += 20;
        S.collects = (S.collects || 0) + 1;
        found++;
        const epNow = epAfterPaths(rootEp, S.p1, depth, bpath, bpath.length);
        const edge = edgePermOf(epNow);
        const slicePerm = slicePermOf(epNow);
        const lb2 = phase2LB(cp, edge, slicePerm);
        if (d1 + lb2 < S.minG1Total) S.minG1Total = d1 + lb2;
        if (d1 + lb2 > limit) return;
        const key = ((cp * 40320 + edge) * 24 + slicePerm) * 7 + (pf + 1);
        const prev = seen.get(key);
        if (prev !== undefined && prev <= d1) return;
        seen.set(key, d1);
        states.push({ p1: S.p1.slice(0, depth).concat(bpath), corner: cp, edge, slicePerm, lb2, prevFace: pf, d1 });
        return;
      }
      const allowed = ALLOWED1[pf + 1];
      S.nodes += allowed.length; // one table lookup per candidate below
      // Order candidate steps by the resulting corner distance so paths
      // landing on cheap phase-2 corners are enumerated first.
      const cand = [];
      for (let k = 0; k < allowed.length; k++) {
        const mv = allowed[k];
        const nt = twistMove[t * 18 + mv];
        const nf = flipMove[f * 18 + mv];
        const ns = sliceMove[s * 18 + mv];
        const nIdx = p1LookupRaw(p1Key(nt, nf, ns));
        if (nIdx < 0 || p1Dist[nIdx] !== dist - 1) continue;
        const ncp = cornerMove18[cp * 18 + mv];
        cand.push({ mv, nt, nf, ns, ncp, cd: distCornerSlice[ncp * 495 + ns] });
      }
      cand.sort((a, b) => a.cd - b.cd || a.mv - b.mv);
      for (const c of cand) {
        S.nodes += 1;
        bpath.push(c.mv);
        bdfs(c.nt, c.nf, c.ns, c.ncp, dist - 1, (c.mv / 3) | 0);
        bpath.pop();
        if (found >= B_PATH_CAP || S.nodes > S.cap) return;
      }
    }
    bdfs(twist, flip, slice, cornerPerm, distB, prevFace);
  }

  function dfs(twist, flip, slice, cornerPerm, par, depth, prevFace, lbKnown, dcsKnown) {
    S.nodes += 2;
    if (S.nodes > S.cap) return;
    const lb1 = lbKnown;
    if (depth + lb1 > maxD1) return;
    if (depth + lb1 > limit) return;
    if (depth + dcsKnown > limit) return;
    if (lb1 <= 7) {
      const idx = p1LookupRaw(p1Key(twist, flip, slice));
      if (idx >= 0) {
        // exact phase-1 distance from the table prunes harder than LB1
        if (depth + p1Dist[idx] > maxD1) return;
        if (depth + p1Dist[idx] > limit) return;
        collectFromTable(idx, twist, flip, slice, cornerPerm, depth, prevFace);
        if (S.nodes > S.cap) return;
      }
    }
    if (depth >= aMax) return;
    const allowed = ALLOWED1[prevFace + 1];
    const base = depth * 18;
    let n = 0;
    for (let k = 0; k < allowed.length; k++) {
      const m = allowed[k];
      const nt = twistMove[twist * 18 + m];
      const nf = flipMove[flip * 18 + m];
      const ns = sliceMove[slice * 18 + m];
      const nc = cornerMove18[cornerPerm * 18 + m];
      const dcs = distCornerSlice[nc * 495 + ns];
      if (depth + 1 + dcs > limit) continue;
      const npar = (m % 3 === 1) ? par : par ^ 1;
      const lb = phase1ChildLB(nt, nf, ns, npar, Math.min(maxD1, limit) - depth - 1 <= 7);
      if (depth + 1 + lb > maxD1) continue;
      if (depth + 1 + lb > limit) continue;
      _o1lb[base + n] = lb;
      _o1key[base + n] = lb > dcs ? lb : dcs;
      _o1dcs[base + n] = dcs;
      _o1m[base + n] = m;
      _o1t[base + n] = nt;
      _o1f[base + n] = nf;
      _o1s[base + n] = ns;
      _o1c[base + n] = nc;
      _o1p[base + n] = npar;
      n++;
    }
    countingOrder(base, n);
    for (let k = 0; k < n; k++) {
      const j = base + _o1ord[base + k];
      const m = _o1m[j];
      S.p1[depth] = m;
      dfs(_o1t[j], _o1f[j], _o1s[j], _o1c[j], _o1p[j], depth + 1, (m / 3) | 0, _o1lb[j], _o1dcs[j]);
      if (S.nodes > S.cap) return;
    }
  }

  const t0 = twistOf(work.co);
  const f0 = flipOf(work.eo);
  const s0 = sliceOf(work.ep);
  const par0 = parityOf(work.ep);
  dfs(t0, f0, s0, cornerPermOf(work.cp), par0, 0, -1, phase1ChildLB(t0, f0, s0, par0), distCornerSlice[cornerPermOf(work.cp) * 495 + s0]);

  S.cap = cap;
  states.sort((a, b) => (a.d1 + a.lb2) - (b.d1 + b.lb2));
  const done = new Set();
  for (let slack = 0; slack <= 12; slack++) {
    if (S.quickMode && best && slack >= 1) break;
    let pending = false;
    for (let si = 0; si < states.length; si++) {
      if (done.has(si)) continue;
      const st = states[si];
      if (st.d1 + st.lb2 > limit) { done.add(si); continue; }
      const bound = Math.min(limit - st.d1, st.lb2 + slack);
      if (bound < st.lb2) { done.add(si); continue; }
      pending = true;
      S.p2moves = [];
      if (phase2DFS(st.corner, st.edge, st.slicePerm, 0, bound, st.prevFace)) {
        best = st.p1.concat(S.p2moves.slice(0, S.p2len));
        limit = best.length - 1;
        done.add(si);
      } else if (bound >= limit - st.d1) {
        done.add(si);
      }
      if (S.nodes > S.cap) break;
    }
    if (S.nodes > S.cap || !pending) break;
  }
  return best;
}

// Merge adjacent same-face moves (powers 1,2,3 quarter units mod 4).
function canonicalize(moves) {
  const out = [];
  for (const m of moves) {
    const face = (m / 3) | 0;
    const units = (m % 3) + 1;
    if (out.length > 0 && ((out[out.length - 1] / 3) | 0) === face) {
      const prev = out.pop();
      const sum = ((prev % 3) + 1 + units) % 4;
      if (sum !== 0) out.push(face * 3 + (sum - 1));
    } else {
      out.push(m);
    }
  }
  return out;
}

function verifySolution(cube, moves) {
  return isSolved(applyMoves(cloneCube(cube), moves));
}

// ---------------------------------------------------------------------------
// Whole-cube rotations (conjugation attempts). Rotating the cube relabels
// faces so the two-phase subgroup axis changes (UD -> RL or FB), which
// gives the search different phase-1/phase-2 splits. Rotations are built
// from facelet geometry: each facelet has a 3D position and normal in the
// Kociemba layout (x toward R, y toward U, z toward F).
// ---------------------------------------------------------------------------

const FACE_NORMALS = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];

function faceletPos(idx) {
  const face = (idx / 9) | 0;
  const r = ((idx % 9) / 3) | 0;
  const c = idx % 3;
  switch (face) {
    case 0: return [c - 1, 1, r - 1];       // U: F at bottom
    case 1: return [1, 1 - r, 1 - c];       // R: F at left
    case 2: return [c - 1, 1 - r, 1];       // F
    case 3: return [c - 1, -1, 1 - r];      // D: F at top
    case 4: return [-1, 1 - r, c - 1];      // L: B at left
    default: return [1 - c, 1 - r, -1];     // B: R at left
  }
}

const SLOT_OF = new Map();
for (let i = 0; i < 54; i++) {
  SLOT_OF.set(faceletPos(i).join(',') + '|' + FACE_NORMALS[(i / 9) | 0].join(','), i);
}

function faceOfNormal(n) {
  for (let f = 0; f < 6; f++) {
    const m = FACE_NORMALS[f];
    if (m[0] === n[0] && m[1] === n[1] && m[2] === n[2]) return f;
  }
  return -1;
}

// A rotation: facelet permutation (dest slot for each source slot), colour
// relabeling, and the face map that sends a solution of the rotated cube
// back to a solution of the original.
function makeRotation(rotVec) {
  const dest = new Array(54);
  for (let src = 0; src < 54; src++) {
    const p = rotVec(faceletPos(src));
    const n = rotVec(FACE_NORMALS[(src / 9) | 0]);
    dest[src] = SLOT_OF.get(p.join(',') + '|' + n.join(','));
  }
  const colorMap = [];
  const faceImage = [];
  for (let f = 0; f < 6; f++) {
    const img = faceOfNormal(rotVec(FACE_NORMALS[f]));
    faceImage.push(img);
    colorMap.push(FACE_NAMES[img]);
  }
  // Solution moves map back through the inverse face image.
  const mapFace = new Array(6);
  for (let f = 0; f < 6; f++) mapFace[faceImage[f]] = f;
  return { dest, colorMap, mapFace };
}

const ROT_X = (v) => [v[0], -v[2], v[1]];   // U -> F
const ROT_Y = (v) => [v[2], v[1], -v[0]];   // F -> R
const ROT_Z = (v) => [-v[1], v[0], v[2]];   // U -> L
const composeVec = (a, b) => (v) => a(b(v));
const ROT_X2 = composeVec(ROT_X, ROT_X);
const ROT_X3 = composeVec(ROT_X2, ROT_X);
const ROT_Y2 = composeVec(ROT_Y, ROT_Y);
const ROT_Y3 = composeVec(ROT_Y2, ROT_Y);
const ROT_Z2 = composeVec(ROT_Z, ROT_Z);
const ROT_Z3 = composeVec(ROT_Z2, ROT_Z);

const ROTATIONS = {
  x: makeRotation(ROT_X), x2: makeRotation(ROT_X2), x3: makeRotation(ROT_X3),
  y: makeRotation(ROT_Y), y2: makeRotation(ROT_Y2), y3: makeRotation(ROT_Y3),
  z: makeRotation(ROT_Z), z2: makeRotation(ROT_Z2), z3: makeRotation(ROT_Z3),
  xz: makeRotation(composeVec(ROT_X, ROT_Z)),
  zx: makeRotation(composeVec(ROT_Z, ROT_X)),
  xy: makeRotation(composeVec(ROT_X, ROT_Y)),
  yx: makeRotation(composeVec(ROT_Y, ROT_X)),
  yz: makeRotation(composeVec(ROT_Y, ROT_Z)),
  zy: makeRotation(composeVec(ROT_Z, ROT_Y)),
};

function rotateCube(cube, rot) {
  const s = cubeToFacelets(cube);
  const out = new Array(54);
  for (let src = 0; src < 54; src++) {
    out[rot.dest[src]] = rot.colorMap[FACE_NAMES.indexOf(s[src])];
  }
  return cubeFromFacelets(out.join(''));
}

// Solve attempts: (rotation, invert) pairs in priority order. The first
// entries change the subgroup axis; later ones add orientation variety.
const ATTEMPTS = [
  [null, false], [null, true],
  [ROTATIONS.x, false], [ROTATIONS.z, false],
  [ROTATIONS.x3, false], [ROTATIONS.z3, false],
  [ROTATIONS.x, true], [ROTATIONS.z, true],
  [ROTATIONS.y, false], [ROTATIONS.y3, false],
  [ROTATIONS.x2, false], [ROTATIONS.z2, false],
  [ROTATIONS.x3, true], [ROTATIONS.z3, true],
  [ROTATIONS.y, true], [ROTATIONS.y2, false],
  [ROTATIONS.xz, false], [ROTATIONS.zx, false],
  [ROTATIONS.xy, false], [ROTATIONS.yx, false],
  [ROTATIONS.yz, false], [ROTATIONS.zy, false],
  [ROTATIONS.xz, true], [ROTATIONS.zx, true],
];

// One attempt: search the transformed cube for a solution strictly below
// incumbentLen, map it back, canonicalize and verify. Sets S.proven when
// the search completed within the cap (no shorter solution exists at all).
function attemptSolve(cube, cap, incumbentLen, rot, invert, maxD1 = 12, mode = 'enum', minD1 = 0) {
  let work = rot ? rotateCube(cube, rot) : cloneCube(cube);
  if (invert) work = invertCube(work);
  const sol = mode === 'mitm' ? searchBest(work, cap, incumbentLen, maxD1) : searchEnum(work, cap, incumbentLen, maxD1, minD1);
  S.spent = (S.spent || 0) + S.nodes;
  // Only the complete enumeration proves absence; MITM is a heuristic.
  S.proven = mode === 'enum' && S.nodes <= S.cap;
  if (!sol) return null;
  let moves = sol;
  if (invert) moves = invertMoves(moves);
  if (rot) moves = moves.map((m) => rot.mapFace[(m / 3) | 0] * 3 + (m % 3));
  moves = canonicalize(moves);
  if (moves.length >= incumbentLen) return null;
  if (!verifySolution(cube, moves)) return null;
  return moves;
}

// Quick solve: a full identity-frame enumeration to depth 12 (its resolved
// levels are recorded in S.quickCompleted for the set scheduler), retrying
// with larger caps (and the inverse frame) until a solution exists.
function solveQuick(cube, cap) {
  if (isSolved(cube)) return [];
  S.quickCompleted = -1;
  let sol = attemptSolve(cube, cap, 22, null, false, 12, 'enum');
  S.quickCompleted = S.completedThrough;
  if (!sol) {
    S.quickMode = true;
    sol = attemptSolve(cube, cap * 3, 25, null, false, 12, 'enum');
    if (!sol) sol = attemptSolve(cube, cap * 3, 25, null, true, 12, 'enum');
    if (!sol) sol = attemptSolve(cube, cap * 12, 25, null, false, 13, 'enum');
    S.quickMode = false;
  }
  return sol;
}

// Solve one cube: quick pass, then attempts in ATTEMPTS order with
// escalating caps until the cube reaches <= 14 moves (par is at least 14,
// so no more points exist), optimality is proven, or attempts run out.
function solveCube(cube, caps) {
  if (isSolved(cube)) return [];
  let best = solveQuick(cube, caps.quick);
  if (!best) return null;
  const provenAt = new Map();
  for (let k = 0; k < caps.rounds.length; k++) {
    if (best.length <= 14) break;
    const frameIdx = (k + 1) % ATTEMPTS.length;
    if ((provenAt.get(frameIdx) || 0) >= caps.rounds[k].maxD1) continue;
    const [rot, invert] = ATTEMPTS[frameIdx];
    const better = attemptSolve(cube, caps.rounds[k].cap, best.length, rot, invert, caps.rounds[k].maxD1, caps.rounds[k].mode);
    if (better) best = better;
    if (S.proven) provenAt.set(frameIdx, caps.rounds[k].maxD1);
  }
  return best;
}

// ---------------------------------------------------------------------------
// Set-level solving: quick pass for all cubes, then improvement tiers under
// one global node budget. A complete enumeration proof depends only on the
// subgroup axis and inversion (orientations within an axis are conjugate),
// so enum tiers run one representative frame per (axis, invert) pair and
// proofs transfer across orientations; partial level completions also
// transfer, letting deeper tiers skip resolved phase-1 depths. Within a
// tier the cube with the longest current solution goes first. Fully
// deterministic: every choice is a function of node counts and lengths.
// ---------------------------------------------------------------------------

const FRAMES = [{ rot: null, invert: false, axis: 0 }, { rot: null, invert: true, axis: 0 }];
for (const name of Object.keys(ROTATIONS)) {
  const rot = ROTATIONS[name];
  const f0 = rot.mapFace[0];
  const axis = (f0 === 0 || f0 === 3) ? 0 : (f0 === 1 || f0 === 4) ? 1 : 2;
  FRAMES.push({ rot, invert: false, axis });
  FRAMES.push({ rot, invert: true, axis });
}

const BUDGET = {
  quick: 400000,
  globalNodes: 7800000,
};

function frameBound(cube, frame) {
  let work = frame.rot ? rotateCube(cube, frame.rot) : cloneCube(cube);
  if (frame.invert) work = invertCube(work);
  const t = twistOf(work.co), f = flipOf(work.eo), s = sliceOf(work.ep);
  const lb = phase1ChildLB(t, f, s, parityOf(work.ep));
  const dcs = distCornerSlice[cornerPermOf(work.cp) * 495 + s];
  return lb > dcs ? lb : dcs;
}

function solveSet(cubes, budget) {
  S.spent = 0;
  const quickCompleted = [];
  const quickMinG1 = [];
  const best = cubes.map((c) => {
    if (isSolved(c)) { quickCompleted.push(-1); quickMinG1.push(Infinity); return []; }
    const s = solveQuick(c, budget.quick);
    quickCompleted.push(S.quickCompleted);
    quickMinG1.push(S.minG1Total);
    return s && verifySolution(c, s) ? s : null;
  });
  const lenOf = (i) => (best[i] ? best[i].length : 25);
  // Per-cube frame bounds, axis representatives and orderings.
  const axisOrder = [];
  const frameOrder = [];
  const axisRep = [];
  for (let i = 0; i < cubes.length; i++) {
    const bounds = FRAMES.map((fr) => frameBound(cubes[i], fr));
    const order = FRAMES.map((_, f) => f).sort((a, b) => bounds[a] - bounds[b] || a - b);
    frameOrder.push(order);
    const rep = new Array(6).fill(-1);
    for (const f of order) {
      const key = FRAMES[f].axis * 2 + (FRAMES[f].invert ? 1 : 0);
      if (rep[key] < 0) rep[key] = f;
    }
    axisRep.push(rep);
    axisOrder.push([0, 1, 2, 3, 4, 5].sort((a, b) => bounds[rep[a]] - bounds[rep[b]] || a - b));
  }
  // completed[i]: axisKey -> deepest phase-1 level proven resolved.
  // promise[i]: axisKey -> smallest d1+lb2 seen at a G1 state (potential).
  const completed = cubes.map((_, i) => {
    const m = new Map();
    if (quickCompleted[i] >= 0) m.set(0, quickCompleted[i]);
    return m;
  });
  const promise = cubes.map(() => new Map());
  // levelProm[i]: axisKey -> minG1Total of the most recent attempt, which
  // enumerated only the deepest level tried so far. Deep-phase picks use
  // it: a shallow promise whose level then completed without a find means
  // that state's phase-2 gap is large, so it must not keep pulling budget.
  const levelProm = cubes.map(() => new Map());
  for (let i = 0; i < cubes.length; i++) {
    // Quick's minG1 mixes all levels <= 12 at a loose limit, so it seeds
    // the shallow promise only, never the deepest-level promise.
    if (quickMinG1[i] !== Infinity) promise[i].set(0, quickMinG1[i]);
  }
  const G = budget.globalNodes;
  const doneOf = (i, key) => completed[i].get(key) ?? -1;
  const promOf = (i, key) => (promise[i].has(key) ? promise[i].get(key) : doneOf(i, key) >= 11 ? 17 : 99);
  const lpromOf = (i, key) => (levelProm[i].has(key) ? levelProm[i].get(key) : promOf(i, key));
  // One enumeration attempt on (cube, axis); updates best/completed/promise.
  // Promise keeps the minimum d1+lb2 over ALL attempts on the combo: a
  // deeper attempt enumerates only its own level, so its minG1Total must
  // not erase the shallower levels' signal.
  function enumAttempt(i, axisKey, maxD1, capWanted, capLimit) {
    const done = doneOf(i, axisKey);
    if (done >= maxD1) return;
    const cap = Math.min(capWanted, capLimit - S.spent);
    if (cap <= 0) return;
    const frame = FRAMES[axisRep[i][axisKey]];
    const better = attemptSolve(cubes[i], cap, lenOf(i), frame.rot, frame.invert, maxD1, 'enum', done + 1);
    if (better) best[i] = better;
    if (S.completedThrough > done) completed[i].set(axisKey, S.completedThrough);
    if (S.minG1Total !== Infinity && S.minG1Total < (promise[i].has(axisKey) ? promise[i].get(axisKey) : Infinity)) promise[i].set(axisKey, S.minG1Total);
    if (S.minG1Total !== Infinity) levelProm[i].set(axisKey, S.minG1Total);
  }
  // Pick the eligible (cube, axis) combo with the largest potential
  // (current length minus promised total); ties: lower promise, longer
  // cube, lower cube index, earlier axis rank. Pure function of lengths
  // and node-derived promises.
  function pickCombo(eligible, promFn = promOf, tieFn = null) {
    let pick = -1, pickKey = -1, pickPot = -Infinity, pickProm = Infinity, pickTie = Infinity, pickRank = Infinity;
    for (let i = 0; i < cubes.length; i++) {
      const len = lenOf(i);
      if (len <= 14) continue;
      for (let p = 0; p < axisOrder[i].length; p++) {
        const axisKey = axisOrder[i][p];
        if (!eligible(i, axisKey, len)) continue;
        const prom = promFn(i, axisKey);
        const pot = len - prom;
        const tie = tieFn ? tieFn(i, axisKey) : 0;
        if (pot > pickPot || (pot === pickPot && (prom < pickProm || (prom === pickProm && (tie < pickTie || (tie === pickTie && (len > lenOf(pick) || (len === lenOf(pick) && p < pickRank)))))))) {
          pick = i; pickKey = axisKey; pickPot = pot; pickProm = prom; pickTie = tie; pickRank = p;
        }
      }
    }
    return pick < 0 ? null : { i: pick, axisKey: pickKey };
  }
  // Phase B11 — breadth: every (cube, axis) combo enumerates phase-1
  // levels up to 11. This is cheap (~10k nodes per combo) and both finds
  // short tails directly and prices every combo's promise before any
  // expensive escalation is allowed to consume the budget.
  for (let rank = 0; rank < 6 && S.spent < G; rank++) {
    for (let i = 0; i < cubes.length && S.spent < G; i++) {
      if (lenOf(i) <= 14) continue;
      enumAttempt(i, axisOrder[i][rank], 11, 120000, G);
    }
  }
  // Phase B12 — complete level 12 on combos whose promise leaves at
  // least two moves on the table (or promises 17 or better). One attempt
  // per combo: a combo whose level 12 exceeds the cap keeps its promise
  // and gets a larger attempt in phase E13 instead of being re-picked.
  const b12Limit = Math.floor(G * 0.81);
  const tried12 = cubes.map(() => new Set());
  // Combos without a deepest-level signal (axis 0, covered by quick's
  // mixed-level bound) are discounted by one move in every pick. Ties
  // prefer the cube with fewer level-12 attempts so far, so breadth
  // reaches every cube instead of deepening a few.
  const effProm = (i, key) => (levelProm[i].has(key) ? promOf(i, key) : promOf(i, key) + 1);
  while (S.spent < b12Limit) {
    const pick = pickCombo((i, key, len) => doneOf(i, key) < 12 && !tried12[i].has(key) && effProm(i, key) <= Math.max(17, len - 2), effProm, (i) => tried12[i].size);
    if (!pick) break;
    tried12[pick.i].add(pick.axisKey);
    enumAttempt(pick.i, pick.axisKey, 12, 220000, b12Limit);
  }
  // Phase E13 — level 13 on the highest-potential combos, judged by the
  // deepest level's promise (see levelProm above). A combo with no
  // deepest-level signal inherits its cube's best signal, discounted.
  const e13Limit = Math.floor(G * 0.96);
  const tried13 = cubes.map(() => new Set());
  const e13Prom = (i, key) => {
    if (levelProm[i].has(key)) return levelProm[i].get(key);
    let m = 99;
    for (const v of levelProm[i].values()) if (v < m) m = v;
    return m === 99 ? 99 : m + 1;
  };
  while (S.spent < e13Limit) {
    const pick = pickCombo((i, key, len) => doneOf(i, key) < 13 && !tried13[i].has(key) && e13Prom(i, key) <= len - 2, e13Prom);
    if (!pick) break;
    tried13[pick.i].add(pick.axisKey);
    enumAttempt(pick.i, pick.axisKey, 13, 1150000, e13Limit);
  }
  // Phase E14 — deep attempts only where the deepest level still
  // promises 15 or better: finish an unfinished level 13, else open 14.
  const e14Limit = Math.floor(G * 0.985);
  const tried14 = cubes.map(() => new Set());
  while (S.spent < e14Limit) {
    const pick = pickCombo((i, key, len) => !tried14[i].has(key) && levelProm[i].has(key) && lpromOf(i, key) <= 15 && len >= 19, lpromOf);
    if (!pick) break;
    tried14[pick.i].add(pick.axisKey);
    enumAttempt(pick.i, pick.axisKey, doneOf(pick.i, pick.axisKey) < 13 ? 13 : 14, 1200000, e14Limit);
  }
  // Phase T — MITM diversity tail over all frames with whatever remains.
  if (S.spent < G) {
    const tried = cubes.map(() => new Set());
    while (S.spent < G) {
      let pick = -1, pickOrd = Infinity;
      for (let i = 0; i < cubes.length; i++) {
        if (lenOf(i) <= 14) continue;
        for (let p = 0; p < frameOrder[i].length; p++) {
          if (tried[i].has(p)) continue;
          if (pick < 0 || lenOf(i) > lenOf(pick) || (lenOf(i) === lenOf(pick) && p < pickOrd)) { pick = i; pickOrd = p; }
          break;
        }
      }
      if (pick < 0) break;
      tried[pick].add(pickOrd);
      const frame = FRAMES[frameOrder[pick][pickOrd]];
      const cap = Math.min(800000, G - S.spent);
      const better = attemptSolve(cubes[pick], cap, lenOf(pick), frame.rot, frame.invert, 14, 'mitm', 0);
      if (better) best[pick] = better;
    }
  }
  return best;
}

function movesToString(moves) {
  return moves.map((m) => FACE_NAMES[(m / 3) | 0] + ['', '2', "'"][m % 3]).join(' ');
}

function main() {
  buildTables();
  const inDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inDir).sort();
  const cubes = ids.map((id) => cubeFromFacelets(readFileSync(join(inDir, id, 'cube.txt'), 'utf8').trim()));
  const solutions = solveSet(cubes, BUDGET);
  ids.forEach((id, i) => {
    mkdirSync(join(outDir, id), { recursive: true });
    const sol = solutions[i];
    writeFileSync(join(outDir, id, 'solution.txt'), (sol ? movesToString(sol) : '') + '\n');
  });
}

// Exports for the test harness; the grader path runs main() only.
export { buildTables, cubeFromFacelets, cubeToFacelets, solvedCube, applyMoves, isSolved, solveQuick, solveCube, solveSet, movesToString, verifySolution, BUDGET, searchBest, searchEnum, attemptSolve, ROTATIONS, rotateCube, canonicalize, invertCube, invertMoves, S, twistOf, flipOf, sliceOf, cornerPermOf, edgePermOf, slicePermOf, phase1LB, phase2LB, cloneCube };
export function _tables() { return { twistMove, flipMove, sliceMove, cornerMove, edgeMove, slicePermMove, cornerMove18, cornerDist, distCornerSlice, pruneTwistSlice, pruneFlipSlice, pruneTwistFlip, pruneCornerSlice, pruneEdgeSlice, SOLVED_SLICE }; }

const invokedAsMain = process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href;
if (invokedAsMain) main();
