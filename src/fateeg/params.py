from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

MAD_TO_SD = 1.4826
DEFAULTS_PATH = Path(__file__).parent / "defaults.yaml"


def _tuples(value):
    if isinstance(value, list):
        return tuple(value)
    if isinstance(value, dict):
        return {k: _tuples(v) for k, v in value.items()}
    return value


DEFAULTS = _tuples(yaml.safe_load(DEFAULTS_PATH.read_text()))


@dataclass
class FatigueParams:
    window_s: float = DEFAULTS["window_s"]
    step_s: float = DEFAULTS["step_s"]
    welch_seg_s: float = DEFAULTS["welch_seg_s"]
    reject_ptp_v: float = DEFAULTS["reject_ptp_v"]
    warn_highpass_below_hz: float = DEFAULTS["warn_highpass_below_hz"]
    warn_lowpass_above_hz: float = DEFAULTS["warn_lowpass_above_hz"]
    warn_sfreq_below_hz: float = DEFAULTS["warn_sfreq_below_hz"]
    warn_duration_below_s: float = DEFAULTS["warn_duration_below_s"]
    roi: tuple = DEFAULTS["roi"]
    baseline_percentile: float = DEFAULTS["baseline_percentile"]
    smooth_windows: int = DEFAULTS["smooth_windows"]
    z_threshold: float = DEFAULTS["z_threshold"]
    min_segment_s: float = DEFAULTS["min_segment_s"]
    penalty_scale: float = DEFAULTS["penalty_scale"]
    aperiodic_range: tuple = DEFAULTS["aperiodic_range"]
    max_n_peaks: int = DEFAULTS["max_n_peaks"]
    slope_alpha: float = DEFAULTS["slope_alpha"]
    individual_alpha: bool = DEFAULTS["individual_alpha"]
    iaf_search_range: tuple = DEFAULTS["iaf_search_range"]
    theta_width: float = DEFAULTS["theta_width"]
    alpha_half_width: float = DEFAULTS["alpha_half_width"]
    bands: dict = field(default_factory=lambda: dict(DEFAULTS["bands"]))

    def __post_init__(self):
        # A single roi string is one channel, not its characters; a partial `bands` keeps the other defaults.
        for f in fields(self):
            value = getattr(self, f.name)
            if f.type in (float, int):
                value = f.type(value)
            elif f.type is tuple:
                value = (value,) if isinstance(value, str) else tuple(value)
            setattr(self, f.name, value)
        self.bands = {**DEFAULTS["bands"], **_tuples(self.bands)}

