"""Defect length error on PCB3 (report section 3), from results/metrics.json."""
import json
from pathlib import Path

PROJ = Path(__file__).resolve().parents[2]
m = json.load(open(PROJ / "results" / "metrics.json"))
m = m.get("per_object", {}).get("visa_pcb3", m)          # combined results: take the PCB3 part
s = m["scores"]
print("TEST length error:", s["length_error_mm"], "mm =", s["length_error_pct"], "%")
print("TRAIN length error:", m["train"]["scores"]["length_error_mm"], "mm =", m["train"]["scores"]["length_error_pct"], "%")
for t, p in m["per_type"].items():
    print(f"  {t:9} length error {p['length_error_mm']} mm | area error {p['area_error_pct']}%")
