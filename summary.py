"""Quick results summary (was notebook cell 6). Run after the pipeline: python summary.py"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OUT = Path(__file__).resolve().parent / "output_karachi"
meta = json.load(open(OUT / "model_metadata.json", encoding="utf-8"))
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

print(f"Buildings: {meta['n_buildings']:,}   ·   run {meta['run_utc']} UTC\n")
print("Data provenance:")
print(pd.DataFrame([{"layer": k, **v} for k, v in meta["provenance"].items()])
      [["layer", "status", "source", "count", "note"]].to_string(index=False))
print("\nAHP consistency ratios (must be < 0.10):", {k: v["CR"] for k, v in meta["ahp"].items()})
s = meta["sensitivity"]
print(f"Monte-Carlo robustness: Spearman ρ mean {s['spearman_mean']:.3f}, 5th pct {s['spearman_p05']:.3f}; "
      f"{s['pct_buildings_category_stable_90']:.1f}% of buildings keep their category in ≥90% of runs")
for h, r in meta.get("validation", {}).items():
    print(f"Validation [{h}] ({r.get('source', '')}): {r['n_incidents']} locations · AUC {r.get('auc', float('nan')):.3f} · "
          f"mean risk percentile {r['mean_percentile']:.1f}")
print()
print(pd.read_csv(OUT / "district_summary.csv").to_string(index=False))
