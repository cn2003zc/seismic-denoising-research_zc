"""=== Support ===
Summarize metrics.jsonl files into CSV and JSON.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def load_last_jsonl(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[-1] if rows else {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize run metrics.")
    parser.add_argument("--runs-root", type=Path, default=Path("work/runs"))
    parser.add_argument("--out-dir", type=Path, default=Path("work/results"))
    args = parser.parse_args()

    rows = []
    for metrics_path in sorted(args.runs_root.rglob("metrics.jsonl")):
        run_dir = metrics_path.parent
        row = {"run": run_dir.name, "run_dir": str(run_dir)}
        config_path = run_dir / "config.json"
        if config_path.exists():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            row.update(
                {
                    "seed": config.get("seed"),
                    "model_variant": config.get("model_variant", "full"),
                    "epochs": config.get("epochs") or config.get("meta_steps"),
                    "base_ch": config.get("base_ch"),
                }
            )
        row.update(load_last_jsonl(metrics_path))
        rows.append(row)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "summary.json"
    csv_path = args.out_dir / "summary.csv"
    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    if rows:
        fieldnames = sorted({key for row in rows for key in row.keys()})
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    print(f"wrote {json_path} and {csv_path}")


if __name__ == "__main__":
    main()

