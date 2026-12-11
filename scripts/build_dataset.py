"""Generisanje dataseta iz configa i sve provere (1–14), sa upisom checks.json.

Primer:
    python scripts/build_dataset.py --config configs/frcsub_v2.yaml
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from twins.checks import run_all_checks  # noqa: E402
from twins.generate import build_dataset, load_config, load_dataset  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Generisanje dataseta i provere.")
    parser.add_argument("--config", required=True, help="config, npr. configs/frcsub_v2.yaml")
    parser.add_argument("--overwrite", action="store_true", help="prepiši postojeći folder iste verzije")
    parser.add_argument("--checks-only", action="store_true", help="samo provere nad postojećim datasetom")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.checks_only:
        out = ROOT / config["paths"]["output"] / config["name"]
    else:
        out = build_dataset(args.config, ROOT, overwrite=args.overwrite)
    print(f"dataset: {out.relative_to(ROOT)}", flush=True)
    tests = subprocess.run([sys.executable, "-m", "pytest", "-q", "--color=no"], cwd=ROOT,
                           capture_output=True, text=True)
    summary = tests.stdout.strip().splitlines()[-1]
    tasks, students, responses = load_dataset(out)
    qmatrix = pd.read_csv(ROOT / config["paths"]["frcsub_qmatrix"])
    results = run_all_checks(config, tasks, students, responses, qmatrix,
                             pytest_result=(summary, tests.returncode == 0))
    (out / "checks.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8")
    for r in results:
        print(f"{'prošlo' if r['passed'] else 'PALO':7} {r['id']:7} {r['description']}: {r['result']}")
    if not all(r["passed"] for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
