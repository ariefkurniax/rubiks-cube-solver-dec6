# Rubik's Cube Solver — make.fun 6 December 2026

Entry for the make.fun bounty
[Build the best Rubik's Cube solver, 6 December 2026](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206)
(`rubiks-cube-solver-01-run-20261206`).

One Node 22 program (`main.ts`, plain erasable TypeScript) answers all 10
instances of a set in a single run: it reads `/input/<id>/cube.txt`
(54-letter Kociemba facelet string) and writes `/output/<id>/solution.txt`
(half-turn-metric move string).

## Algorithm

Kociemba two-phase search, strengthened:

- **Phase 1** brings the cube into the subgroup G1 (corner twist 0, edge
  flip 0, slice edges in the slice), guided by three BFS pruning tables
  (twist×slice, flip×slice, twist×flip), the exact phase-1 distance table
  (depth ≤ 7) used as a child lower bound, and a (cornerPerm×slice)
  projection bound on the total remaining moves.
- **Phase 2** solves inside G1 with the 10 subgroup moves, guided by two
  BFS pruning tables (cornerPerm×slicePerm, edgePerm×slicePerm).
- Two phase-1 engines search for strictly shorter totals: complete
  enumeration per phase-1 depth (immediate exact-bound phase-2 attempts
  tighten the total mid-enumeration, then slack rounds), and a
  meet-in-the-middle search against the exact phase-1 distance table that
  enumerates canonical shortest paths to G1 with half its budget reserved
  for phase-2 completions.
- Improvement search runs on transformed cubes — the inverse cube and
  whole-cube rotations that change the subgroup axis (UD → RL/FB). A
  complete enumeration proof depends only on the axis and inversion, so
  the scheduler runs one representative frame per (axis, invert) pair and
  transfers proofs — including partial per-depth completions — across
  orientations.
- The 10 cubes share one global node budget in phases. Breadth first:
  every (cube, axis) pair enumerates phase-1 levels to depth 11, then
  depth 12 in order of potential (current length minus the smallest
  phase-1+phase-2 bound seen), with ties preferring cubes that have had
  fewer depth-12 attempts so no cube is starved. Then depth-13 attempts
  on the highest-potential pairs — judged by the deepest level's bound,
  so a shallow bound whose level already completed without a find stops
  pulling budget — selective depth-14 attempts, and a meet-in-the-middle
  diversity tail over all frames. Cubes stop at 14 moves (par is at
  least 14). All budgets are node counts — the wall clock is never
  read, so two runs are byte-identical.
- Every accepted solution is canonicalized and verified on the cubie model
  before use.

All move and pruning tables are generated at start-up into typed arrays;
the repository ships no lookup tables.

## Run locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
cat out/i001/solution.txt
```

With the make.fun kit, grade it as the server does:

```sh
node <kit>/cli/makefun.mjs grade-local --kit <kit> --bot .
```

## License

MIT — see `LICENSE`.
