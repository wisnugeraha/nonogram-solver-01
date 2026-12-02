# nonogram-solver-01

![](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)

A nonogram solver for the make.fun competition
[nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202):
one program answers all 10 puzzles of a set in a single run.

## Approach

- **Exact line solving** by forward/backward dynamic programming: for each
  row and column, the cells every consistent placement of its clue agrees
  on, iterated to a fixed point. The DP runs on scratch buffers reused
  across calls, and propagation is incremental — a search child only
  re-solves the lines its branch touched.
- **Probing** (failed literals) at the root: each unknown cell is tried
  both ways with incremental propagation; a value that contradicts forces
  the other one.
- **Depth-first search** branching on the line with the fewest consistent
  placements (counted by a capped DP), trying each of its placements in
  turn, or a single cell when a line has too many placements to enumerate.
- **Deterministic by construction**: fixed search order and fixed
  per-puzzle node/trial budgets, no clock, no randomness — two runs write
  byte-identical outputs.

## Run

```bash
MAKEFUN_INPUT_DIR=<input dir> MAKEFUN_OUTPUT_DIR=<output dir> node main.ts
```

Reads `/input/<id>/puzzle.txt` for each instance and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row).
Node 22, no dependencies, Node built-ins only.

Practice set score: **600,000** (6 of 10 puzzles solved; the four 60–70
puzzles are left unsolved within their work budgets).

## License

MIT (see LICENSE).
