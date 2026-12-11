"""Treniranje neuronskog blizanca iz komandne linije.

Primer:
    python scripts/train_twin.py --data datasets/frcsub_v1 --out models/frcsub_v1_transformer
    python scripts/train_twin.py --data datasets/frcsub_v1 --out /tmp/smoke --max-steps 200
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from twins.nn.train import train  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Treniranje transformer blizanca (FrcSub).")
    parser.add_argument("--data", required=True, help="folder dataseta, npr. datasets/frcsub_v1")
    parser.add_argument("--out", required=True, help="folder za model i rezultate")
    parser.add_argument("--epochs", type=int, default=None, help="najviše epoha (podrazumevano 30)")
    parser.add_argument("--device", default=None, help="mps, cuda ili cpu (podrazumevano automatski)")
    parser.add_argument("--max-steps", type=int, default=None, help="najviše koraka (brza provera)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--select", default="grade_match",
                        choices=["grade_match", "answer_possible", "trace_possible"],
                        help="validaciona metrika za izbor najboljeg modela")
    parser.add_argument("--patience", type=int, default=5, help="epoha bez poboljšanja pre prekida")
    args = parser.parse_args()
    train(args.data, args.out, epochs=args.epochs, device=args.device, max_steps=args.max_steps,
          seed=args.seed, log=lambda text: print(text, flush=True),
          select_metric=args.select, patience=args.patience)


if __name__ == "__main__":
    main()
