"""
Data loading, canonical pitch standardization (105x68 m), attacking-direction
normalization (left-to-right), ghost-player filtering, and minute-weighted
season aggregate consolidation (Passing + Physical) for pressescape.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

CANONICAL_PITCH_LENGTH = 105.0
CANONICAL_PITCH_WIDTH = 68.0
GHOST_PLAYER_IDS = frozenset({973077})
SET_PIECE_START_PREFIXES = ("throw_in_", "corner_", "free_kick_", "goal_kick_")


def is_open_play_start_type(start_type: object) -> bool:
    """Return True if a possession start_type is open play (excluding set-piece restarts)."""
    if start_type is None or pd.isna(start_type):
        return False
    return not str(start_type).startswith(SET_PIECE_START_PREFIXES)


def resolve_data_dir(data_dir: str | Path | None = None) -> Path:
    """Resolve SkillCorner opendata root directory without duplicating raw files."""
    if data_dir is not None:
        p = Path(data_dir)
    elif os.environ.get("SKILLCORNER_DATA_DIR"):
        p = Path(os.environ["SKILLCORNER_DATA_DIR"])
    else:
        p = Path(__file__).resolve().parent.parent.parent / "opendata"
    if not (p / "data" / "matches.json").exists():
        raise FileNotFoundError(
            f"SkillCorner opendata not found at '{p}'. Pass --data-dir or set SKILLCORNER_DATA_DIR."
        )
    return p


def scale_to_canonical_pitch(
    x: float | np.ndarray,
    y: float | np.ndarray,
    pitch_length: float,
    pitch_width: float,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Rescale pitch coordinates from native stadium dimensions to canonical 105 x 68 m."""
    sx = CANONICAL_PITCH_LENGTH / float(pitch_length)
    sy = CANONICAL_PITCH_WIDTH / float(pitch_width)
    return x * sx, y * sy


def normalize_tracking_frame(
    players: dict[int, tuple[float, float, bool]],
    ball: tuple[float, float] | None,
    attacking_side: str,
) -> tuple[dict[int, tuple[float, float, bool]], tuple[float, float] | None]:
    """Rotate canonical-scaled tracking frame so attacking team plays left-to-right (+x)."""
    if attacking_side == "left_to_right":
        return players, ball
    flipped_players = {pid: (-x, -y, det) for pid, (x, y, det) in players.items()}
    flipped_ball = (-ball[0], -ball[1]) if ball is not None else None
    return flipped_players, flipped_ball


def load_match_catalog(data_dir: Path) -> list[dict]:
    """Load all 20 matches from matches.json (retaining match 1953632 despite status quirk)."""
    cat_path = data_dir / "data" / "matches.json"
    catalog = json.loads(cat_path.read_text(encoding="utf-8"))
    return sorted(catalog, key=lambda m: int(m["id"]))


def load_match_metadata(data_dir: Path, match_id: int) -> dict:
    """Load per-match JSON metadata."""
    path = data_dir / "data" / "matches" / str(match_id) / f"{match_id}_match.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_dynamic_events(data_dir: Path, match_id: int) -> pd.DataFrame:
    """Load dynamic events for one match, filtering ghost player IDs absent from roster."""
    path = data_dir / "data" / "matches" / str(match_id) / f"{match_id}_dynamic_events.csv"
    df = pd.read_csv(path, low_memory=False)
    df = df[~df["player_id"].isin(GHOST_PLAYER_IDS)].copy()
    return df


def _fast_frame_id(line: str) -> int:
    if line.startswith('{"frame": '):
        comma = line.find(",", 10)
        if comma > 10:
            return int(line[10:comma])
    return int(json.loads(line)["frame"])


def stream_tracking_frames(
    jsonl_path: Path,
    needed_frames: Iterable[int],
    pitch_length: float,
    pitch_width: float,
) -> dict[int, dict]:
    """Stream tracking JSONL and JSON-parse ONLY requested frames, rescaled to 105 x 68 m."""
    target_set = set(int(f) for f in needed_frames)
    sx = CANONICAL_PITCH_LENGTH / float(pitch_length)
    sy = CANONICAL_PITCH_WIDTH / float(pitch_width)
    frames: dict[int, dict] = {}
    if not target_set:
        return frames

    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            fr = _fast_frame_id(line)
            if fr in target_set:
                rec = json.loads(line)
                pdata: dict[int, tuple[float, float, bool]] = {}
                for p in rec.get("player_data") or []:
                    if p.get("x") is not None and p.get("y") is not None:
                        pdata[int(p["player_id"])] = (
                            float(p["x"]) * sx,
                            float(p["y"]) * sy,
                            bool(p.get("is_detected", False)),
                        )
                bd = rec.get("ball_data") or {}
                bxy = (
                    (float(bd["x"]) * sx, float(bd["y"]) * sy)
                    if bd.get("x") is not None and bd.get("y") is not None
                    else None
                )
                frames[fr] = {"players": pdata, "ball": bxy}
    return frames


def consolidate_passing_and_physical(
    pas_df: pd.DataFrame,
    phys_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Consolidate multi-row season Passing and Physical aggregates weighted by minutes
    into exactly 1 row per player_id (resolving multi-position and transferred players).
    """
    pas = pas_df.copy()
    pas["w_tip"] = pas["performance_included_count"].fillna(1.0) * pas["minutes_tip"].fillna(20.0)
    pas_rows = []
    for pid, g in pas.groupby("player_id", sort=True):
        w = np.clip(g["w_tip"].to_numpy(dtype=float), 1e-6, None)
        pas_rows.append(
            {
                "player_id": int(pid),
                "pas_matches": int(g["performance_included_count"].sum()),
                "pass_pct_macro": float(np.average(g["pass_pct_completed"].fillna(0.0), weights=w)),
                "onetouch_p30tip": float(np.average(g["pass_count_onetouch_attempted_p30tip"].fillna(0.0), weights=w)),
                "quickpass_p30tip": float(np.average(g["pass_count_quickpass_attempted_p30tip"].fillna(0.0), weights=w)),
                "lb_completed_p30tip": float(np.average(g["pass_count_linebreak_completed_p30tip"].fillna(0.0), weights=w)),
                "difficult_pass_p30tip": float(np.average(g["pass_count_difficultpass_attempted_p30tip"].fillna(0.0), weights=w)),
            }
        )
    df_pas = pd.DataFrame(pas_rows)

    phys = phys_df.copy()
    phys["w_all"] = phys["count_match"].fillna(1.0) * phys["minutes_full_all"].fillna(60.0)
    phys_rows = []
    for pid, g in phys.groupby("player_id", sort=True):
        w = np.clip(g["w_all"].to_numpy(dtype=float), 1e-6, None)
        phys_rows.append(
            {
                "player_id": int(pid),
                "psv99": float(np.average(g["psv99"].fillna(g["psv99"].mean()), weights=w)),
                "meddecel_tip": float(np.average(g["meddecel_count_full_tip"].fillna(0.0), weights=w)),
                "explaccel_tip": float(np.average(g["explacceltohsr_count_full_tip"].fillna(0.0), weights=w)),
            }
        )
    df_phys = pd.DataFrame(phys_rows)
    return df_pas.merge(df_phys, on="player_id", how="outer")


def consolidate_season_aggregates(data_dir: Path) -> pd.DataFrame:
    """Load and consolidate Passing + Physical season aggregates."""
    agg = data_dir / "data" / "aggregates"
    pas_df = pd.read_csv(agg / "aus1league_passingaggregates_20242025.csv")
    phys_df = pd.read_csv(agg / "aus1league_physicalaggregates_20242025.csv")
    return consolidate_passing_and_physical(pas_df, phys_df)
