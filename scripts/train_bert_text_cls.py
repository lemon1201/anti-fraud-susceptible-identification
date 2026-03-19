import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1] / 'src'))

import argparse

import pandas as pd

from afsi.training.bert_classifier import BertTrainConfig, train_bert_classifier


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--text-col", default="page_text")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--model-name", default="bert-base-chinese")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    train_df = pd.read_csv(args.train)
    val_df = pd.read_csv(args.val)

    cfg = BertTrainConfig(model_name=args.model_name, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    train_bert_classifier(
        train_texts=train_df[args.text_col].fillna("").astype(str).tolist(),
        train_labels=train_df[args.label_col].astype(int).tolist(),
        val_texts=val_df[args.text_col].fillna("").astype(str).tolist(),
        val_labels=val_df[args.label_col].astype(int).tolist(),
        out_dir=args.out,
        cfg=cfg,
    )
    print(f"BERT model saved to: {args.out}")

