[![Bounty](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/garapansaya/nonogram-solver-01/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/garapansaya/nonogram-solver-01/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

# Nonogram Solver

An exact nonogram (paint-by-numbers) solver written from scratch for make.fun's
["Build the best nonogram solver, 2 December 2026" bounty](https://make.fun/bounty/nonogram-solver-01-run-20261202)
($150 in USDC, 50 paid places). One program answers all 10 drawn puzzles in a
single run: line solving by forward/backward dynamic programming, propagation
to a fixpoint over dirty lines, cell probing (each unknown cell tried filled
and empty), and deterministic depth-first search over single cells with
backtracking. Branching is guided by placement-count marginals (the cell the
row/column marginals are most sure about, likelier value first). The search
is bounded by a deterministic budget counted in line solves, never by the
clock, so two executions write byte-identical outputs.

## Run locally

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

`main.ts` is plain JavaScript in a `.ts` file (Node 22 erasable syntax, no
dependencies). It reads `/input/<id>/puzzle.txt` (or `MAKEFUN_INPUT_DIR`) and
writes `/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row).

## Practice result

Practice score **600,000 / 1,000,000** (i001–i006 solved, i007–i010 unsolved),
well above the house baseline line-guess 1.0.0 (200,000). Slowest grade-local
execution 9.2 s of the 60 s wall budget. Deterministic: two runs on the
practice set write byte-identical outputs.
