"""Ensure exp03 root is in sys.path for tests."""
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
exp03_root = Path(__file__).resolve().parent

for p in (str(repo_root), str(exp03_root)):
    if p not in sys.path:
        sys.path.insert(0, p)
