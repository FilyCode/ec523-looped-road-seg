"""Control B (persistent per-step cap 16): isolated copy of submission/, never imported by the
real staff predict.py directly (it hardcodes `from submission.model import build_refiner`).
scripts/run_predict_capb.py registers this package under the name "submission" in sys.modules
before importing staff predict.py, so the real runner uses this code without cli/submission/
(frozen, D004) ever being edited or touched on disk.
"""
