"""Apply mask-only Stage 2 lineage revision to an external tracker's CTC RES directory."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lineage_inference import export_ctc_results, load_external_ctc_tracks, run_external_tracker_revision


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Closed-form mask-only Stage 2 adapter for external trackers.")
    p.add_argument("--input-res", type=Path, required=True, help="External tracker CTC RES folder (mask*.tif + res_track.txt).")
    p.add_argument("--out", type=Path, required=True, help="Output CTC RES folder with revised lineage and identical masks.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ext_pkg = load_external_ctc_tracks(args.input_res)
    revised = run_external_tracker_revision(ext_pkg)
    export_ctc_results(revised["masks"], revised["rendered"]["tracks"], args.out, digits=ext_pkg["digits"])
    summary = {"scale_m": revised["scale"], "solver": revised["info"]}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
