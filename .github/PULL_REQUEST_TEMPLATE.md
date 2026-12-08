## Summary
- **Target:** <!-- `st-knn` / `bvh8` / `new backend` / `bugfix` / `docs` -->
- **Idea (1–3 sentences):** <!-- What did you change and why does it help? -->
- **Co-Author Name / Handle:** <!-- How you'd like to be credited in AUTHORS.md & the paper -->

## Benchmark Results (`bash scripts/score.sh`)
- **Hardware:** <!-- e.g., Apple M3 Max (30-core GPU), macOS 15.x -->

### Before (`main`)
<!-- Paste the Overall PR Summary table from `bash scripts/score.sh` on `main` -->

### After (this PR)
<!-- Paste the Overall PR Summary table from `bash scripts/score.sh` on your branch -->

## Checklist
- [ ] `Invalid == 0` on all 5 scenarios
- [ ] Did not modify `Sources/fcd-bench/Oracle.swift` or `main.swift` (unless this is an explicit oracle bugfix PR)
- [ ] Algorithm is general (no scene-specific heuristics or hardcoded mesh dimensions)
