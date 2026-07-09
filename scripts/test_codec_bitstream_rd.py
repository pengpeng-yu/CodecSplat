import argparse
import os
import subprocess
from pathlib import Path


DEFAULT_LMBS = ["16.0", "1024.0"]
SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_SCRIPTS = {
    "dl3dv": SCRIPT_DIR / "test_dl3dv_view8_256x448.sh",
    "re10k": SCRIPT_DIR / "test_re10k_view2_256x256.sh",
}


def parse_lmbs(cli_lmbs: list[str]) -> list[str]:
    return cli_lmbs if cli_lmbs else DEFAULT_LMBS


def run_dataset(dataset: str, lmb: str) -> None:
    env = os.environ.copy()
    env["lmb"] = lmb
    subprocess.run(["bash", str(DATASET_SCRIPTS[dataset])], check=True, env=env)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run test_dl3dv_view8_256x448.sh and/or "
            "test_re10k_view2_256x256.sh for one or more lmb values."
        )
    )
    parser.add_argument(
        "run",
        nargs="?",
        default="all",
        choices=["all", "dl3dv", "re10k"],
        help="which benchmark to run",
    )
    parser.add_argument(
        "lmbs",
        nargs="*",
        help="lambda value(s); defaults to 16.0 1024.0",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    lmbs = parse_lmbs(args.lmbs)
    datasets = ["dl3dv", "re10k"] if args.run == "all" else [args.run]

    for dataset in datasets:
        for lmb in lmbs:
            run_dataset(dataset, lmb)


if __name__ == "__main__":
    main()
