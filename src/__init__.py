"""pressescape: 2D Voronoi escape geometry, closing kinematics, and PROE scouting."""

from .data_loader import (
    CANONICAL_PITCH_LENGTH,
    CANONICAL_PITCH_WIDTH,
    consolidate_season_aggregates,
    load_match_catalog,
    normalize_tracking_frame,
    scale_to_canonical_pitch,
)
from .spatial_features import (
    VORONOI_NGON_SIDES,
    VORONOI_TACTICAL_RADIUS_M,
    compute_defender_closing_kinematics,
    compute_local_voronoi_polygon,
    compute_max_free_exit_sector,
    compute_open_forward_lanes,
    extract_press_escape_features,
    extract_single_possession_features,
)
from .model import (
    compute_calibration_slope,
    compute_ece,
    empirical_bayes_shrinkage,
    evaluate_press_escape_models,
)

__all__ = [
    "CANONICAL_PITCH_LENGTH",
    "CANONICAL_PITCH_WIDTH",
    "VORONOI_TACTICAL_RADIUS_M",
    "VORONOI_NGON_SIDES",
    "consolidate_season_aggregates",
    "load_match_catalog",
    "normalize_tracking_frame",
    "scale_to_canonical_pitch",
    "compute_defender_closing_kinematics",
    "compute_local_voronoi_polygon",
    "compute_max_free_exit_sector",
    "compute_open_forward_lanes",
    "extract_press_escape_features",
    "extract_single_possession_features",
    "compute_calibration_slope",
    "compute_ece",
    "empirical_bayes_shrinkage",
    "evaluate_press_escape_models",
]
