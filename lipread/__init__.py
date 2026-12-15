"""Lipread: silent dictation by visual speech recognition.

This package must stay cheap to import: the camera, keyboard and model libraries are
imported only where they are used, so tests can run without a display or webcam.
"""
import os

__version__ = "0.1.0.dev0"

# Lipread runs from a source checkout: models (benchmarks/), configuration (configs/)
# and user data (data/) live next to the package, and paths are resolved from here.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
