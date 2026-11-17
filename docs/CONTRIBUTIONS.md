# Contribution log (through the midway, Nov 2) and what's next

One row per person. The "Task" column covers work through the midway report only, since after that point the
team agreed everyone would pitch in on shared work rather than have separate individual assignments. The
"Planned next" column looks forward and reflects what each person is currently focused on or interested in.

Table 1. Team member contributions (through the midway, Nov 2) and planned next work

| Name | Task (through the midway) | Planned next |
|---|---|---|
| Philipp | Set up the shared project environment and codebase<br>Wrote the data audit and memory-usage checks<br>Built the core model<br>Designed two of the comparison baselines (a simplified one-step version and a version without shared weights)<br>Added a third baseline (one trained without feedback)<br>Ran the full pipeline test end to end<br>Submitted the midway package | Figuring out when training should stop during cross-validation, looking into why one data group behaves oddly during testing, checking why the model's error on held-out data rises later in training, and cleaning up small gaps left in the predicted road masks |
| Rocio | Built, tested, and trained one of the comparison baselines (a version with a smaller per-step correction) on her own machine<br>Ran the full pipeline test end to end<br>Co-wrote the predictions document for the midway experiments | Continuing to test different image encoders — a larger encoder already performed a bit better in testing, but the team is sticking with the current one for now since switching would mean rebuilding the data cache and re-running the whole testing process; deciding whether that's worth pursuing further |
| Tzu-tong | Has not yet completed the full pipeline test | Testing different optimizers, regularization methods, and the way the model upsamples its output back to full resolution |

One planned task (pretraining the model on artificially damaged labels, so it learns to repair mistakes) was
never started by the midway, and isn't attributed to any one person.
