"""Distinguishing Cell Division from Mask Splits through Daughter Motion and Lineage Inference."""
from __future__ import annotations

from .dynamics import LOG2PI, QUAD, STEPS, Movie, normal, t5, transition
from .io_ctc import (
    discover_ctc_sequence,
    export_ctc_results,
    load_ctc_masks,
    load_ctc_raw_movie,
    load_external_ctc_tracks,
    parse_track_file,
    read_tiff_any,
    write_tiff_uint,
)
from .metrics import compute_chota, evaluate_lineage_against_ctc_gt
from .stage2 import (
    CandidateForest,
    ClosedFormMaskAdapter,
    Stage1WindowAdapter,
    build_pure_mask_movie,
    equal_budget_pruning,
    estimate_post_coalescence_miss,
    render_revised_forest,
    run_external_tracker_revision,
    run_stage2_revision,
    score_competing_actions,
    solve_lineage_milp,
    validate_rendered_tracks,
)


def __getattr__(name: str):
    if name in (
        "CanonicalLineageTree",
        "IndependentDaughterModel",
        "build_masks_from_tids",
        "extract_video_observations",
        "fit_and_build_stage1_forest",
        "independent_view",
    ):
        from . import stage1 as _stage1

        return getattr(_stage1, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "STEPS",
    "QUAD",
    "LOG2PI",
    "Movie",
    "normal",
    "t5",
    "transition",
    "read_tiff_any",
    "write_tiff_uint",
    "discover_ctc_sequence",
    "load_ctc_raw_movie",
    "load_ctc_masks",
    "parse_track_file",
    "load_external_ctc_tracks",
    "export_ctc_results",
    "extract_video_observations",
    "fit_and_build_stage1_forest",
    "IndependentDaughterModel",
    "independent_view",
    "CanonicalLineageTree",
    "build_masks_from_tids",
    "CandidateForest",
    "Stage1WindowAdapter",
    "ClosedFormMaskAdapter",
    "build_pure_mask_movie",
    "estimate_post_coalescence_miss",
    "score_competing_actions",
    "solve_lineage_milp",
    "equal_budget_pruning",
    "render_revised_forest",
    "validate_rendered_tracks",
    "run_stage2_revision",
    "run_external_tracker_revision",
    "evaluate_lineage_against_ctc_gt",
    "compute_chota",
]
