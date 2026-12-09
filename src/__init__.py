"""pressescape: 2D Voronoi escape geometry, closing kinematics, kloppy adapter, and PROE scouting."""

from .data_loader import (
    CANONICAL_PITCH_LENGTH,
    CANONICAL_PITCH_WIDTH,
    consolidate_season_aggregates,
    is_open_play_start_type,
    load_match_catalog,
    normalize_tracking_frame,
    scale_to_canonical_pitch,
)
from .kloppy_adapter import extract_frame_kinematics_from_kloppy
from .model import (
    compute_calibration_slope,
    compute_ece,
    empirical_bayes_shrinkage,
    evaluate_press_escape_models,
)
from .spatial_features import (
    FORBIDDEN_POST_EVENT_COLS,
    GEOMETRIC_PRESSURE_DIST_M,
    PRUNED_COLLINEAR_COLS,
    VORONOI_NGON_SIDES,
    VORONOI_TACTICAL_RADIUS_M,
    compute_defender_closing_kinematics,
    compute_honest_net_action_epv,
    compute_local_voronoi_polygon,
    compute_max_free_exit_sector,
    compute_open_forward_lanes,
    extract_press_escape_features,
    extract_single_possession_features,
)
from .viz import plot_fig1_spatial_geometry, plot_fig2_shap_and_scouting

__all__ = [
    "CANONICAL_PITCH_LENGTH",
    "CANONICAL_PITCH_WIDTH",
    "FORBIDDEN_POST_EVENT_COLS",
    "GEOMETRIC_PRESSURE_DIST_M",
    "PRUNED_COLLINEAR_COLS",
    "VORONOI_TACTICAL_RADIUS_M",
    "VORONOI_NGON_SIDES",
    "consolidate_season_aggregates",
    "is_open_play_start_type",
    "load_match_catalog",
    "normalize_tracking_frame",
    "scale_to_canonical_pitch",
    "extract_frame_kinematics_from_kloppy",
    "compute_defender_closing_kinematics",
    "compute_honest_net_action_epv",
    "compute_local_voronoi_polygon",
    "compute_max_free_exit_sector",
    "compute_open_forward_lanes",
    "extract_press_escape_features",
    "extract_single_possession_features",
    "compute_calibration_slope",
    "compute_ece",
    "empirical_bayes_shrinkage",
    "evaluate_press_escape_models",
    "plot_fig1_spatial_geometry",
    "plot_fig2_shap_and_scouting",
]
