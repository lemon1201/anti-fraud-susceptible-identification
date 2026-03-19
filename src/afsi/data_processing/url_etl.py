from __future__ import annotations

import pandas as pd

from afsi.data_processing.common import clean_text, ensure_parent, split_df


def build_url_dataset(raw_path: str, out_dir: str) -> None:
    df = pd.read_csv(raw_path)
    df = df.drop_duplicates(subset=["url", "page_text"]).copy()
    df["page_text"] = df["page_text"].fillna("").map(clean_text)
    for col in ["whois_age_days", "domain_segments", "has_at_symbol", "has_ip_in_domain", "label"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    train_df, val_df, test_df = split_df(df, label_col="label")

    ensure_parent(f"{out_dir}/train.csv")
    train_df.to_csv(f"{out_dir}/train.csv", index=False)
    val_df.to_csv(f"{out_dir}/val.csv", index=False)
    test_df.to_csv(f"{out_dir}/test.csv", index=False)
