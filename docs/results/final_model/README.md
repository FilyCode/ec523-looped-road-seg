# Final model: training record

`run.json` is a byte-identical copy of `$TEAM/runs/cv5_w12_final_tversky_e60s21_hedge_s11/run.json` (the final
model since 2026-12-10, the 6th submission: all labelled tiles, seed 11, 60-epoch cosine stopped at epoch 21),
sha256 `ca1c863e0a795027336cfdb715e01043a51ad7c4c1893c1df73e5173bccf4b59`. It holds the full training config (the
source of `scripts/method_diagram.py --model final`), GPU-hours and peak memory. Its config equals the earlier
final model's (`cv5_w10_final_tversky_e60s33_final`, the 2nd submission, D063; run.json sha256
`4c1b4d6b550c1bbe91191819fc98f385177cd7ae66fa46641dea0b8ce36557a9`) except `name` and `stop_epoch` (33 -> 21). The
final model has no out-of-sample score of its own (KL-124, KL-160); see `docs/REPORT_FACTS.md` section 0 and
`docs/HANDIN_CANDIDATES_COMPARISON.md`.
