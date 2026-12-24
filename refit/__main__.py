"""Run from the repository root with python -m refit --chain PATH."""
import argparse
from pathlib import Path

from .run import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chain", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("refit-output"))
    parser.add_argument("--draws", type=int, default=11000)
    parser.add_argument("--seed", type=int, default=241204430)
    args = parser.parse_args()
    report = run(args.chain, args.out, args.draws, args.seed)
    print(f"{report['n']} draws, {report['unique']} distinct parameter sets")
    incomplete = False
    for key, counts in report["counts"].items():
        good = counts.get("ok", 0)
        print(f"{key}: {good}/{report['n']} fits")
        incomplete |= good != report["n"]
    if incomplete:
        raise SystemExit(f"Some probes failed. See {args.out / 'summary.json'} and fits.npz.")


if __name__ == "__main__":
    main()
