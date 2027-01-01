from importlib.metadata import version

__version__ = version("fateeg")

from .main import RecordingResult, Results, run

__all__ = ["run", "Results", "RecordingResult"]
