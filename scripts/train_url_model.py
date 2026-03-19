import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from afsi.ml.fusion_models import train_fusion_bundle, save_bundle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/seed/url_train_sample.csv")
    parser.add_argument("--out", default="artifacts/url")
    parser.add_argument("--bert-model", default="bert-base-chinese")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    physical_x = np.column_stack(
        [
            df["whois_age_days"].fillna(0).to_numpy(dtype=float),
            df["domain_segments"].fillna(0).to_numpy(dtype=float),
            df["has_at_symbol"].fillna(0).to_numpy(dtype=float),
            df["has_ip_in_domain"].fillna(0).to_numpy(dtype=float),
            df["url"].fillna("").map(len).to_numpy(dtype=float),
        ]
    )
    y = df["label"].to_numpy(dtype=int)
    texts = df["page_text"].fillna("").astype(str).tolist()

    bundle = train_fusion_bundle(texts, physical_x, y, bert_model_name=args.bert_model)
    save_bundle(bundle, Path(args.out))
    print(f"URL model saved to: {args.out}")


if __name__ == "__main__":
    main()
