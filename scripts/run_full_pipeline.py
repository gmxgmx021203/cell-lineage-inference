"""Run Stage 1 + Stage 2 lineage reconstruction on a microscopy sequence and frozen segmentation masks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lineage_inference import (
    build_masks_from_tids,
    export_ctc_results,
    fit_and_build_stage1_forest,
    load_ctc_masks,
    load_ctc_raw_movie,
    run_stage2_revision,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Two-stage label-free cell lineage reconstruction on frozen masks.")
    p.add_argument("--images", type=Path, required=True, help="Directory of raw microscopy frames (t000.tif ...).")
    p.add_argument("--masks", type=Path, required=True, help="Directory of frozen instance masks (mask000.tif ...).")
    p.add_argument("--out", type=Path, required=True, help="Output directory in Cell Tracking Challenge RES format.")
    p.add_argument("--seed", type=int, default=101, help="Stage 1 initialization seed (paper uses 101, 102, 103).")
    p.add_argument("--em-rounds", type=int, default=8, help="Unlabeled EM rounds in Stage 1 (default: 8).")
    p.add_argument("--stage1-only", action="store_true", help="Export Stage 1 candidate forest without Stage 2.")
    p.add_argument("--independent-motion", action="store_true", help="Table 2 ablation: independent daughter decoding.")
    p.add_argument("--no-contact", action="store_true", help="Table 2 ablation: disable shared-mask contact & dual-ID.")
    p.add_argument("--no-maturity", action="store_true", help="Table 2 ablation: disable Stage 2 age maturity.")
    p.add_argument("--no-fragment", action="store_true", help="Table 2 ablation: disable transient fragment model.")
    p.add_argument("--no-post-contact-vis", action="store_true", help="Table 2 ablation: uniform post-contact dropout.")
    p.add_argument("--no-sister-fusion", action="store_true", help="Ablation: forbid 1-frame newborn sister fusion.")
    p.add_argument(
        "--equal-budget",
        choices=["shortest_cycle", "local_confidence", "single_id_milp"],
        default=None,
        help="Table 2 equal-budget split revocation control.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    raw_frames, digits_img = load_ctc_raw_movie(args.images)
    masks_list, digits_msk = load_ctc_masks(args.masks, prefix="mask")
    if len(raw_frames) != len(masks_list):
        raise ValueError(f"Frame count mismatch: {len(raw_frames)} raw images vs {len(masks_list)} mask frames.")
    digits = digits_msk or digits_img

    s1_out = fit_and_build_stage1_forest(
        masks_list=masks_list,
        raw_frames=raw_frames,
        seed=args.seed,
        em_rounds=args.em_rounds,
        independent_decoding=args.independent_motion,
    )
    obs = s1_out["obs"]
    shape_hw = (int(obs["H"]), int(obs["W"]))

    if args.stage1_only:
        rendered = s1_out["stage1"]["rec"]
        info = {"stage": "stage1_only", "scale_m": s1_out["stage1"]["scale"]}
    else:
        s2_out = run_stage2_revision(
            obs=obs,
            model=s1_out["model"],
            z_list=s1_out["z_list"],
            stage1_pkg=s1_out["stage1"],
            allow_contact=not args.no_contact,
            allow_fragment=not args.no_fragment,
            allow_sister_fusion=not args.no_sister_fusion,
            post_coal_vis=not args.no_post_contact_vis,
            use_maturity=not args.no_maturity,
            equal_budget_mode=args.equal_budget,
        )
        rendered = s2_out["rendered"]
        info = {
            "stage": "full_two_stage",
            "scale_m": s2_out["scale"],
            "p_miss": round(s2_out["miss"], 6),
            "p_miss_post_contact": round(s2_out["post_coal_miss"], 6),
            "solver": s2_out["info"],
        }

    out_masks = build_masks_from_tids(obs["frames"], masks_list, rendered["tids"], shape_hw)
    export_ctc_results(out_masks, rendered["tracks"], args.out, digits=digits)
    (args.out / "summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
