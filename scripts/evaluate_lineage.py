"""Evaluate a Cell Tracking Challenge RES directory against GT/TRA annotations (Fam9, CHOTA, short cycles)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lineage_inference.metrics import DATASET_FRAME_DT_HOURS, evaluate_lineage_against_ctc_gt


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Fam9, CHOTA, divisions, and <1.5h cycles on CTC output.")
    p.add_argument("--gt-tra", type=Path, required=True, help="CTC reference TRA directory (man_track.txt + man_track*.tif).")
    p.add_argument("--res", type=Path, required=True, help="Predicted CTC RES directory (res_track.txt + mask*.tif).")
    p.add_argument(
        "--dataset",
        choices=sorted(DATASET_FRAME_DT_HOURS.keys()),
        default=None,
        help="Optional CTC dataset name to set physical frame interval dt (hours).",
    )
    p.add_argument("--dt-hours", type=float, default=1.0 / 6.0, help="Frame interval in hours if --dataset is omitted.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    dt_h = DATASET_FRAME_DT_HOURS[args.dataset] if args.dataset else args.dt_hours
    metrics = evaluate_lineage_against_ctc_gt(args.gt_tra, args.res, dt_hours=dt_h)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
