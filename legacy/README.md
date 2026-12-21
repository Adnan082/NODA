# Legacy results (pre-fix code)

Everything in this folder was produced by the code **before** the December 2026 audit
fixes. It is kept as evidence of what was originally reported. **Do not cite these
numbers as current results.** See `../audit/` for the audit material.

| File | Generated (from file timestamps, UTC+1) | Source code state | Committed in |
|---|---|---|---|
| `assets/divergence_seed0.png` | 2026-08-04 23:26 | `src/` as of `d9e89e7` | `5b240e5` |
| `assets/experiment2_cost.png`, `results/experiment2_table.txt` | 2026-08-04 23:30 | `src/` as of `d9e89e7` | figure: `5b240e5`; table: not previously committed |
| `assets/experiment4_*.png`, `results/experiment4_table.txt` | 2026-08-04 23:53 | `src/` as of `d9e89e7` | figures: `5b240e5`; table: not previously committed |
| `assets/experiment3_*.png`, `results/experiment3_table.txt` | 2026-08-05 00:14 | `src/` as of `5b240e5` | figures: `5b240e5`; table: not previously committed |

The runs did not record their own commit. The source state is inferred by comparing file
timestamps with the git history: the files were generated shortly before the commits that
followed them, and `a4d8316` changed no file under `src/`.

`ood_field_check.png` (file timestamp 2026-08-04 23:04) was a diagnostic, not a README
figure. It is kept because its left panel shows that the "in-distribution" test field is
a laminar stripe pattern, not turbulence.
