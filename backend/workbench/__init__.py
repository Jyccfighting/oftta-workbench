"""OFTTA reproduction workbench."""
"""Expose the shared OFTTA implementation to the workbench package."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
