"""
Local package
"""

from pathlib import Path

HERE = Path(__file__).resolve()
PROJECT_ROOT = HERE.parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
