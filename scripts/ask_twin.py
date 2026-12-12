"""Pitaj blizanca iz terminala: veštine + zadatak -> trag i odgovor kao kod učenika iz tog stanja.

Primer:
    python scripts/ask_twin.py --skills 2,7 --task "4 1/4 - 2 3/4" --n 5
    python scripts/ask_twin.py --skills 1,2,3,4,5,6,7,8 --task "skrati 12/18" --greedy
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from twins.nn.train import load_model  # noqa: E402
from twins.nn.twin import TASK_FORMATS, TwinInputError, render_text, solve  # noqa: E402


def main():
    formats = "; ".join(f"{name}: \"{example}\"" for name, example in TASK_FORMATS)
    parser = argparse.ArgumentParser(description="Blizanac rešava zadatak kao učenik iz zadatog stanja.",
                                     epilog=f"Formati zadataka: {formats}")
    parser.add_argument("--skills", required=True,
                        help="brojevi veština koje učenik ima, npr. 2,7 (prazno \"\" = nijedna)")
    parser.add_argument("--task", required=True, help="zadatak, npr. \"4 1/4 - 2 3/4\"")
    parser.add_argument("--n", type=int, default=5, help="broj učenika (uzoraka) iz tog stanja")
    parser.add_argument("--greedy", action="store_true", help="samo jedan, najverovatniji odgovor")
    parser.add_argument("--model", default=str(ROOT / "models" / "frcsub_v2_transformer"))
    parser.add_argument("--device", default=None, help="mps, cuda ili cpu (podrazumevano automatski)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    model, tokenizer = load_model(args.model, device=args.device)
    try:
        result = solve(model, tokenizer, args.skills, args.task, n=args.n, greedy=args.greedy,
                       seed=args.seed)
    except TwinInputError as error:
        print(f"Neispravan unos: {error}")
        sys.exit(2)
    print(render_text(result))


if __name__ == "__main__":
    main()
