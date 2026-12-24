"""Run phases 1 → 4 in order."""
import subprocess
import sys


def run(script: str) -> None:
    r = subprocess.run([sys.executable, script], check=False)
    if r.returncode != 0:
        sys.exit(r.returncode)


def main() -> None:
    for s in (
        "phase1_preprocess.py",
        "phase2_features.py",
        "phase3_train.py",
        "phase4_shap.py",
    ):
        print("\n===", s, "===\n")
        run(s)
    print("\nDone.")


if __name__ == "__main__":
    main()
