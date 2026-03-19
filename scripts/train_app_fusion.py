import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1] / 'src'))

import argparse

from afsi.training.fusion_trainers import train_app_fusion


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/processed/app")
    parser.add_argument("--bert-model-dir", default="artifacts/bert_app")
    parser.add_argument("--out", default="artifacts/app")
    args = parser.parse_args()
    train_app_fusion(args.data_dir, args.bert_model_dir, args.out)
    print(f"APP fusion model saved to: {args.out}")

