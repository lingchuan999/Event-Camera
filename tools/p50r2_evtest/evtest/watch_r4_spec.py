"""Phase 5.0-R4 watch_r4 acceptance specification (frozen before the run).

Shared input spec only: thresholds, expected geometry, tier mapping and the
formula used to check timecodes. Main and independent verifiers import this
module for constants but implement their statistics and judgements separately.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

R4_SCHEMA = "p50r4"
R4_MODE = "watch_r4"
PLAN_VERSION = "r4-plan-1"

#: Frozen performance / evidence thresholds (task book R4 section F and D).
THRESHOLDS: Dict[str, Any] = {
    "overlap_s": 1800.0,
    "first_frame_ms": 8000.0,
    "mean_display_fps": 24.0,
    "second_fraction_min": 0.95,
    "second_frames_min": 23,
    "stall_ms_threshold": 1000.0,
    "max_stalls": 0,
    "max_manual_refresh": 0,
    "latency_p95_upper_ms": 2000.0,
    "samples_per_terminal_min": 20,
    "samples_per_segment_min": 3,
    "segments": 6,
    "probe_interval_s": 2.0,
    "probe_coverage_min": 0.95,
    "probe_max_gap_s": 5.0,
    "ocr_success_min": 0.99,
    "capture_per_segment_min": 1,
    "clock_max_age_ms": 20000.0,
    "clock_error_delta_ms": 1.0,
    "bandwidth_sd_over_hd_max": 0.60,
    "quality_frames_min": 30,
    "detail_hd_median_min": 0.70,
    "detail_margin_pp_min": 20.0,
    "detail_frame_pass_ratio_min": 0.90,
    "quality_bandwidth_min_s": 120.0,
    "hd_width": 1280,
    "hd_height": 720,
    "sd_width": 640,
    "sd_height": 360,
    "live_width": 1280,
    "live_height": 360,
}

#: Frozen terminal plan for the formal R4 run (simulated logical terminals).
TERMINAL_PLAN: List[Dict[str, Any]] = [
    {"terminal_id": "T01", "role": "desktop", "client_kind": "desktop",
     "network_kind": "lan", "tier": "raw",
     "expected_width": 1280, "expected_height": 720,
     "expected_layout_prefix": "single;source="},
    {"terminal_id": "T02", "role": "desktop", "client_kind": "desktop",
     "network_kind": "wifi", "tier": "raw",
     "expected_width": 1280, "expected_height": 720,
     "expected_layout_prefix": "single;source="},
    {"terminal_id": "T03", "role": "mobile", "client_kind": "mobile",
     "network_kind": "cellular", "tier": "sd",
     "expected_width": 640, "expected_height": 360,
     "expected_layout_prefix": "single;scale=0.5;"},
]

TIER_DIMS = {
    "raw": (THRESHOLDS["hd_width"], THRESHOLDS["hd_height"]),
    "sd": (THRESHOLDS["sd_width"], THRESHOLDS["sd_height"]),
    "live": (THRESHOLDS["live_width"], THRESHOLDS["live_height"]),
}

TIER_LAYOUT_PREFIX = {
    "raw": "single;source=",
    "sd": "single;scale=0.5;",
    "live": "side_by_side;",
}

#: Sub-check ids used by both verifiers (diff compares statuses per id).
CHECK_IDS = [
    "R4.input_manifest",
    "R4.browser_summary",
    "R4.gateway_sessions",
    "R4.terminal_probes",
    "R4.ocr_identity",
    "R4.tier_dimensions",
    "R4.render_evidence",
    "R4.display_continuity",
    "R4.latency_measurement",
    "R4.measurement_provenance",
    "R4.captures_identity",
    "R4.bandwidth_sd_hd",
    "R4.quality_b2",
    "R4.terminal_end_state",
]

#: Checks required for the R4 software verdict.
REQUIRED_CHECKS = list(CHECK_IDS)


def expected_timecode(frame_idx: int, fps: int = 25) -> str:
    sec, ms = divmod(int(frame_idx) * 1000 // int(fps), 1000)
    hh, rem = divmod(sec, 3600)
    mm, ss = divmod(rem, 60)
    return "T%02d:%02d:%02d.%03d" % (hh, mm, ss, ms)


def linear_p95(values: List[float]) -> float:
    """Linear-interpolated 95th percentile (frozen definition: numpy linear)."""
    if not values:
        return float("nan")
    s = sorted(float(v) for v in values)
    if len(s) == 1:
        return s[0]
    rank = 0.95 * (len(s) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return s[lo]
    frac = rank - lo
    return s[lo] + (s[hi] - s[lo]) * frac


def frozen_thresholds_match(manifest_thresholds: Any) -> Tuple[bool, List[str]]:
    """The manifest may restate the frozen thresholds but may not override them."""
    if not isinstance(manifest_thresholds, dict):
        return False, ["thresholds missing from manifest"]
    bad = []
    for k, v in THRESHOLDS.items():
        if k not in manifest_thresholds:
            bad.append(f"missing:{k}")
        elif manifest_thresholds[k] != v:
            bad.append(f"changed:{k}:{manifest_thresholds[k]}!={v}")
    for k in manifest_thresholds:
        if k not in THRESHOLDS:
            bad.append(f"unknown:{k}")
    return (not bad), bad


def expected_terminal(tid: str) -> Dict[str, Any]:
    for t in TERMINAL_PLAN:
        if t["terminal_id"] == tid:
            return dict(t)
    return {}


def wrap_dims_ok(tier: str, width: Any, height: Any) -> bool:
    exp = TIER_DIMS.get(tier)
    if exp is None:
        return False
    return int(width or 0) == exp[0] and int(height or 0) == exp[1]


def layout_ok(tier: str, layout: Any) -> bool:
    if not isinstance(layout, str):
        return False
    prefix = TIER_LAYOUT_PREFIX.get(tier, "")
    if not layout.startswith(prefix):
        return False
    if tier == "raw":
        return "source=1280x720" in layout
    if tier == "sd":
        return "out=640x360" in layout and "scale=0.5" in layout
    if tier == "live":
        return ("color=640x360" in layout and "event=640x360" in layout
                and "total=1280x360" in layout)
    return False
