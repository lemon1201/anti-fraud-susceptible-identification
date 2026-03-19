from __future__ import annotations

import pandas as pd

from afsi.data_processing.common import clean_text, ensure_parent, split_df


def build_app_dataset(raw_path: str, out_dir: str) -> None:
    df = pd.read_csv(raw_path)
    df = df.drop_duplicates(subset=["package_name", "app_text"]).copy()
    df["app_text"] = df["app_text"].fillna("").map(clean_text)
    df["permissions"] = df["permissions"].fillna("")
    df["behavior_flags"] = df["behavior_flags"].fillna("")
    df["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(0)

    train_df, val_df, test_df = split_df(df, label_col="label")

    ensure_parent(f"{out_dir}/train.csv")
    train_df.to_csv(f"{out_dir}/train.csv", index=False)
    val_df.to_csv(f"{out_dir}/val.csv", index=False)
    test_df.to_csv(f"{out_dir}/test.csv", index=False)
