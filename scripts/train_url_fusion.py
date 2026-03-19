import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1] / 'src'))

import argparse

from afsi.training.fusion_trainers import train_url_fusion


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/processed/url")
    parser.add_argument("--bert-model-dir", default="artifacts/bert_url")
    parser.add_argument("--out", default="artifacts/url")
    args = parser.parse_args()
    train_url_fusion(args.data_dir, args.bert_model_dir, args.out)
    print(f"URL fusion model saved to: {args.out}")

