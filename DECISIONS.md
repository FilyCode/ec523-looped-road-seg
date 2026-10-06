# Decision log

## D001 — Repository layout (2026-10-06)

**Decision**: One private repo, `FilyCode/ec523-looped-road-seg`, containing the staff starter
kit exactly as distributed (`cli/`, `handout/`, `README.md`, `VALIDATION.md`) plus team
scaffolding. Staff-owned files stay unmodified so diffs against the official release stay clean.

**Data and weights are never committed** (`.gitignore`): course data, checkpoints
(`*.safetensors`), runs and caches live on SCC project storage. Results that go into the report
are reproduced from committed scripts and configs.

**Claude Code**: the repo carries only project rules (`CLAUDE.md`, `.claude/settings.json`).
Personal agents/skills of individual members stay outside the repo.
