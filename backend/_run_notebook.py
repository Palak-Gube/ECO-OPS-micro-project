"""Execute miccroproject notebook with local data paths; print model metrics from outputs."""
from __future__ import annotations
import asyncio
import sys

#if sys.platform.startswith("win"):
 #   try:
  #      asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
   # except Exception:
    #    pass
import json
import re
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "backend" / "miccroproject (1).ipynb"
OUT_NOTEBOOK = ROOT / "backend" / "miccroproject_executed.ipynb"
CLEAN_CSV = ROOT / "outputs" / "cleaned.csv"
ARTIFACT_DIR = ROOT / "outputs" / "eco_notebook_run"


def main() -> int:
    if not CLEAN_CSV.is_file():
        print(f"Missing data: {CLEAN_CSV}", file=sys.stderr)
        return 1
    if not NOTEBOOK.is_file():
        print(f"Missing notebook: {NOTEBOOK}", file=sys.stderr)
        return 1

    nb = nbformat.read(NOTEBOOK, as_version=4)
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        src = cell.source
        if "RAW_PATH" in src and "/content/" in src:
            src = re.sub(
                r'RAW_PATH\s*=\s*["\'][^"\']+["\']',
                f'RAW_PATH = r"{CLEAN_CSV.as_posix()}"',
                src,
                count=1,
            )
            src = re.sub(
                r'OUT_DIR\s*=\s*Path\(["\'][^"\']+["\']\)',
                f'OUT_DIR = Path(r"{ARTIFACT_DIR.as_posix()}")',
                src,
                count=1,
            )
            cell.source = src
            break

    client = NotebookClient(
        nb,
        timeout=3600,
        kernel_name="eco-ops-venv",
        allow_errors=True,
    )
    try:
        client.execute()
    except Exception as e:
        print("NotebookClient error:", e, file=sys.stderr)

    nbformat.write(nb, OUT_NOTEBOOK)
    print(f"Wrote executed notebook: {OUT_NOTEBOOK}\n")

    # Extract evaluate / ensemble print lines from code cell outputs
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code" or not cell.get("outputs"):
            continue
        for out in cell.outputs:
            if out.output_type != "stream":
                continue
            text = out.get("text", "")
            if isinstance(text, list):
                text = "".join(text)
            for line in text.splitlines():
                if "| R2=" in line or "ensemble_weighted" in line or "Active models" in line:
                    print(line)

    metrics_path = ARTIFACT_DIR / "model_metrics.json"
    if metrics_path.is_file():
        print(f"\n--- {metrics_path.name} ---")
        print(json.dumps(json.loads(metrics_path.read_text(encoding="utf-8")), indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
