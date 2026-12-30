from importlib.metadata import version

__version__ = version("fateeg")

from .config import FatigueConfig, load_profile
from .export.mne import add_fatigue_metadata
from .main import RecordingResult, Results, analyze, estimate_personal_fatigue, run, run_experiment

__all__ = ["FatigueConfig", "load_profile", "run", "run_experiment", "analyze", "Results", "RecordingResult",
           "estimate_personal_fatigue", "add_fatigue_metadata"]
