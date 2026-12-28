from pathlib import Path

from openf1_pace.pipeline import run

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    run(root / "data" / "openf1_2023_2025.pkl", root / "outputs")
