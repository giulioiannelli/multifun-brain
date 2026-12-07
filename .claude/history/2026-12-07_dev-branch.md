# 2026-12-07 — `dev` becomes the integration branch

**Why.** The user wants `main` left untouched as the stable line while work
continues.

**What.**
- New long-lived branch `dev` (from `main` @ `b69fc01`), set as the GitHub
  default branch, so new PRs target it by default.
- Feature branches and worktrees start from `dev`; PRs merge into `dev`
  when CI is green. `main` only moves when the user asks to release
  `dev` → `main`.
- CI (`.github/workflows/ci.yml`) runs on pushes and PRs to both `main`
  and `dev`.
- Rules updated in `CLAUDE.md` (Active context) and
  `.claude/guide/best-practices.md` (Branching + commits).
- Same day: all old feature branches deleted locally and on GitHub.
