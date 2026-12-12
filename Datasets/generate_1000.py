"""Reproduce the original concentric-ring dataset generation procedure."""

from pathlib import Path
import sys

if __package__ != "Datasets":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Datasets.generate_100000 import main


if __name__ == "__main__":
    main(legacy=True)
