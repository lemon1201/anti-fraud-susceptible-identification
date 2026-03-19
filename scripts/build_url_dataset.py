import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1] / 'src'))

import argparse

from afsi.data_processing.url_etl import build_url_dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/seed/url_train_sample.csv")
    parser.add_argument("--out", default="data/processed/url")
    args = parser.parse_args()
    build_url_dataset(args.raw, args.out)
    print(f"URL dataset built: {args.out}")

