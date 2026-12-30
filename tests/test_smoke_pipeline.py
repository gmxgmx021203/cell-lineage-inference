"""Integration and unit tests for Stage 2 MILP, external mask adapter, CTC I/O, metrics, and Stage 1 fitting."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lineage_inference import (
    CandidateForest,
    ClosedFormMaskAdapter,
    build_pure_mask_movie,
    equal_budget_pruning,
    evaluate_lineage_against_ctc_gt,
    export_ctc_results,
    load_ctc_masks,
    load_ctc_raw_movie,
    load_external_ctc_tracks,
    render_revised_forest,
    run_external_tracker_revision,
    score_competing_actions,
    solve_lineage_milp,
    validate_rendered_tracks,
    write_tiff_uint,
)
from lineage_inference.stage2 import _lower_median


def _draw_disk(arr: np.ndarray, cy: float, cx: float, rad: float, label: int) -> None:
    yy, xx = np.ogrid[: arr.shape[0], : arr.shape[1]]
    mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= rad * rad
    arr[mask] = label


def _build_synthetic_ctc_sequence(base_dir: Path) -> tuple[Path, Path, Path, Path]:
    """Create a 16-frame 2D sequence with three-generation mitosis, shared-mask contact, and over-segmentation."""
    img_dir = base_dir / "01"
    msk_dir = base_dir / "01_MASKS"
    gt_dir = base_dir / "01_GT" / "TRA"
    ext_dir = base_dir / "01_EXT_RES"
    for d in (img_dir, msk_dir, gt_dir, ext_dir):
        d.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(101)
    n_frames = 16
    H, W = 96, 96

    gt_tracks = [
        (1, 0, 4, 0),
        (2, 5, 10, 1),
        (3, 5, 10, 1),
        (4, 11, 15, 2),
        (5, 11, 15, 2),
        (6, 11, 15, 3),
        (7, 11, 15, 3),
        (8, 0, 15, 0),
    ]
    (gt_dir / "man_track.txt").write_text(
        "".join(f"{i} {a} {b} {p}\n" for i, a, b, p in gt_tracks),
        encoding="utf-8",
    )

    ext_masks = []
    for t in range(n_frames):
        gt_m = np.zeros((H, W), dtype=np.uint16)
        seg_m = np.zeros((H, W), dtype=np.uint16)

        if t <= 4:
            _draw_disk(gt_m, 34, 34 + 0.5 * t, 6.0, 1)
            _draw_disk(seg_m, 34, 34 + 0.5 * t, 6.0, 1)
        elif t <= 10:
            dy = 7.0 + 0.6 * (t - 5)
            _draw_disk(gt_m, 34 - dy, 38, 4.8, 2)
            _draw_disk(gt_m, 34 + dy, 38, 4.8, 3)
            if t == 7:
                _draw_disk(seg_m, 24.5, 38, 7.2, 2)
                _draw_disk(seg_m, 34 + dy, 38, 4.8, 3)
            else:
                _draw_disk(seg_m, 34 - dy, 38, 4.8, 2)
                _draw_disk(seg_m, 34 + dy, 38, 4.8, 3)
                if t == 8:
                    _draw_disk(seg_m, 34 + dy + 5.5, 43.5, 2.6, 9)
        else:
            dy = 10.6
            dx = 5.2 + 0.4 * (t - 11)
            _draw_disk(gt_m, 34 - dy, 38 - dx, 4.0, 4)
            _draw_disk(gt_m, 34 - dy, 38 + dx, 4.0, 5)
            _draw_disk(gt_m, 34 + dy, 38 - dx, 4.0, 6)
            _draw_disk(gt_m, 34 + dy, 38 + dx, 4.0, 7)
            _draw_disk(seg_m, 34 - dy, 38 - dx, 4.0, 4)
            _draw_disk(seg_m, 34 - dy, 38 + dx, 4.0, 5)
            _draw_disk(seg_m, 34 + dy, 38 - dx, 4.0, 6)
            _draw_disk(seg_m, 34 + dy, 38 + dx, 4.0, 7)

        ny = 16.0 + 1.2 * t if t != 7 else 24.0
        nx = 38.0 if 6 <= t <= 8 else (32.0 + 0.8 * t)
        _draw_disk(gt_m, ny, nx, 4.6, 8)
        if t != 7:
            _draw_disk(seg_m, ny, nx, 4.6, 8)

        img = 100.0 + 120.0 * (seg_m > 0).astype(np.float32) + rng.normal(0.0, 6.0, size=(H, W)).astype(np.float32)
        write_tiff_uint(img_dir / f"t{t:03d}.tif", np.clip(img, 0, 255).astype(np.uint8))
        write_tiff_uint(msk_dir / f"mask{t:03d}.tif", seg_m)
        write_tiff_uint(gt_dir / f"man_track{t:03d}.tif", gt_m)
        ext_masks.append(seg_m)

    naive_ext_tracks = [
        (1, 0, 4, 0),
        (2, 5, 7, 1),
        (10, 8, 10, 2),
        (11, 8, 15, 2),
        (3, 5, 7, 1),
        (12, 8, 10, 3),
        (9, 8, 8, 3),
        (4, 11, 15, 10),
        (5, 11, 15, 10),
        (6, 11, 15, 12),
        (7, 11, 15, 12),
        (8, 0, 6, 0),
    ]
    relabeled_ext = []
    for t, m in enumerate(ext_masks):
        out = m.copy()
        if 8 <= t <= 10:
            out[m == 2] = 10
            out[m == 3] = 12
        if t >= 8:
            out[m == 8] = 11
        relabeled_ext.append(out)
    export_ctc_results(relabeled_ext, naive_ext_tracks, ext_dir, digits=3)
    return img_dir, msk_dir, gt_dir, ext_dir


def test_order_statistics() -> None:
    """Verify lower-middle order-statistic median on even and odd sample counts."""
    assert _lower_median(np.array([1.0, 9.0, 2.0, 4.0])) == 2.0
    assert _lower_median(np.array([5.0, 1.0, 9.0])) == 5.0
    np.testing.assert_array_equal(_lower_median(np.array([[2.0, 5.0], [9.0, 1.0]]), axis=0), [2.0, 1.0])


def test_pipeline_and_metrics() -> None:
    """Verify Stage 2 MILP, fragment-donor exclusivity, equal-budget controls, zero-padding invariance, and Stage 1."""
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        img_dir, msk_dir, gt_dir, ext_dir = _build_synthetic_ctc_sequence(base)

        raw_frames, digits = load_ctc_raw_movie(img_dir)
        masks_list, _ = load_ctc_masks(msk_dir)
        assert len(raw_frames) == len(masks_list) == 16 and digits == 3

        # 1. Stage 2 competing window models, MILP, equal-budget controls, and external adapter
        ext_pkg = load_external_ctc_tracks(ext_dir)
        m, _c_masks, bounds, std_la = build_pure_mask_movie(ext_pkg)
        sc = CandidateForest(m, ext_pkg["rec"], mature_scale=6.0)
        law = ClosedFormMaskAdapter(m, sc, bounds, std_la)
        opts, when = score_competing_actions(sc, law, law.div, shared_window=True, post_coal_vis=True)
        sol, info = solve_lineage_milp(sc, opts, when, age=True)
        assert info["gap"] == 0.0
        assert info["fragment_donor_conflicts"] == 0
        rendered_full = render_revised_forest(sc, sol)
        assert validate_rendered_tracks(m, rendered_full)

        n_rev = sum(a[0] != "D" for a, _ in sol.values())
        for shortest_flag in (True, False):
            eq_ren = equal_budget_pruning(sc, opts, when, n_rev, shortest_cycle=shortest_flag)
            assert validate_rendered_tracks(m, eq_ren)

        ext_rev = run_external_tracker_revision(ext_pkg)
        assert ext_rev["info"]["fragment_donor_conflicts"] == 0
        out_ext = base / "01_OUT_EXT"
        export_ctc_results(ext_rev["masks"], ext_rev["rendered"]["tracks"], out_ext, digits=3)
        met_before = evaluate_lineage_against_ctc_gt(gt_dir, ext_dir, dt_hours=0.5)
        met_after = evaluate_lineage_against_ctc_gt(gt_dir, out_ext, dt_hours=0.5)
        assert 0.0 < met_after["CHOTA"] <= 100.0
        assert met_after["short_cycles_lt_1p5h"] <= met_before["short_cycles_lt_1p5h"]

        # Verify evaluator invariance when predictions use 4-digit padding against 3-digit GT masks
        for p in sorted(out_ext.glob("mask*.tif")):
            p.rename(out_ext / ("mask0" + p.name[4:]))
        assert evaluate_lineage_against_ctc_gt(gt_dir, out_ext, dt_hours=0.5) == met_after

        # 2. If PyTorch is installed, verify Stage 1 EM fitting and independent-motion propagation to Stage 2
        try:
            import torch  # noqa: F401
        except ImportError:
            print("[INFO] PyTorch not installed in active environment; skipping Stage 1 live fit.")
            return

        from lineage_inference import build_masks_from_tids, fit_and_build_stage1_forest, run_stage2_revision
        from lineage_inference import stage1, stage2

        s1_out = fit_and_build_stage1_forest(masks_list, raw_frames, seed=101, em_rounds=2)
        s2_full = run_stage2_revision(s1_out["obs"], s1_out["model"], s1_out["z_list"], s1_out["stage1"])
        assert s2_full["info"]["gap"] == 0.0
        assert s2_full["info"]["fragment_donor_conflicts"] == 0

        fitted = s1_out["model"]
        ind_pkg = stage1.decode_stage1_candidate_forest(fitted, s1_out["z_list"], s1_out["obs"], masks_list, True)
        with patch.object(stage2, "Stage1WindowAdapter", wraps=stage2.Stage1WindowAdapter) as spy_adapter:
            run_stage2_revision(s1_out["obs"], fitted, s1_out["z_list"], ind_pkg)
            law_used = spy_adapter.call_args.args[0]
            assert isinstance(law_used, stage1.IndependentDaughterModel) and not law_used.enable_spindle_dipole
        assert not isinstance(fitted, stage1.IndependentDaughterModel) and fitted.enable_spindle_dipole

        out_int = base / "01_OUT_INT"
        shape_hw = (int(s1_out["obs"]["H"]), int(s1_out["obs"]["W"]))
        out_masks = build_masks_from_tids(s1_out["obs"]["frames"], masks_list, s2_full["rendered"]["tids"], shape_hw)
        export_ctc_results(out_masks, s2_full["rendered"]["tracks"], out_int, digits=3)
        met_int = evaluate_lineage_against_ctc_gt(gt_dir, out_int, dt_hours=0.5)
        assert 0.0 <= met_int["CHOTA"] <= 100.0


if __name__ == "__main__":
    test_order_statistics()
    test_pipeline_and_metrics()
    print("[PASS] All Stage 1/2 unit and end-to-end integration tests passed.")
