"""--train then --evaluate for config.yaml, REUSING the golden template + PatchCore bank already copied into
models/visa_pcb3 (built by exp_bank.py with the same settings), instead of rebuilding them (~15 min saved).
Everything else is the project's own run_train / run_evaluate. Run from defect-inspection/."""
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[2]   # the project folder (with main.py)
sys.path.insert(0, str(PROJ))
from main import load_config               # noqa: E402
import src.train as train                   # noqa: E402
from src.evaluate import run_evaluate       # noqa: E402

cfg = load_config(str(PROJ / "config.yaml"))
train.build_template = lambda cfg, cat, log=print: log(f"  [{cat}] reusing existing template.npz + patchcore.pt")
train.run_train(cfg)
run_evaluate(cfg)
