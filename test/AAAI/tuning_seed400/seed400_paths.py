"""Locations of the local seed-400 inputs and summaries."""
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
PREFLIGHT = ROOT / "data/ratflow/camera_ready_preflight_seed400"
TUNING_RESULTS = ROOT / "data/ratflow/camera_ready_tuning_seed400"
ORIGINAL_PREFLIGHT = Path("results/ratflow/camera_ready_preflight_seed400")
WITHDRAWN_PREFLIGHT = ROOT / "data/ratflow/binomial_depth_seed400/withdrawn" / ORIGINAL_PREFLIGHT


def recorded_path(value):
    """Resolve a repository-relative path recorded before or after the move."""
    path = Path(str(value).replace("\\", "/"))
    if path.is_relative_to(ORIGINAL_PREFLIGHT):
        return PREFLIGHT / path.relative_to(ORIGINAL_PREFLIGHT)
    return ROOT / path
