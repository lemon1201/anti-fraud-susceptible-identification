import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from afsi.ml.fusion_models import train_fusion_bundle, save_bundle


SENSITIVE = {"READ_SMS", "READ_CONTACTS", "RECORD_AUDIO", "READ_CALL_LOG"}


def _count_sensitive(perms: str) -> int:
    if not isinstance(perms, str) or not perms:
        return 0
    vals = [x.strip() for x in perms.split("|") if x.strip()]
    return sum(1 for x in vals if x in SENSITIVE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/seed/app_train_sample.csv")
    parser.add_argument("--out", default="artifacts/app")
    parser.add_argument("--bert-model", default="bert-base-chinese")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    physical_x = np.column_stack(
        [
            df["package_name"].fillna("").map(len).to_numpy(dtype=float),
            df["permissions"].fillna("").map(lambda x: len([v for v in str(x).split("|") if v])).to_numpy(dtype=float),
            df["permissions"].fillna("").map(_count_sensitive).to_numpy(dtype=float),
            df["behavior_flags"].fillna("").map(lambda x: len([v for v in str(x).split("|") if v])).to_numpy(dtype=float),
        ]
    )
    y = df["label"].to_numpy(dtype=int)
    texts = df["app_text"].fillna("").astype(str).tolist()

    bundle = train_fusion_bundle(texts, physical_x, y, bert_model_name=args.bert_model)
    save_bundle(bundle, Path(args.out))
    print(f"APP model saved to: {args.out}")


if __name__ == "__main__":
    main()
