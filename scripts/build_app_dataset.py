import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1] / 'src'))

import argparse

from afsi.data_processing.app_etl import build_app_dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/seed/app_train_sample.csv")
    parser.add_argument("--out", default="data/processed/app")
    args = parser.parse_args()
    build_app_dataset(args.raw, args.out)
    print(f"APP dataset built: {args.out}")

