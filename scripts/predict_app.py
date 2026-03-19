import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1] / 'src'))

import argparse
import json
import numpy as np

from afsi.inference.fusion_predictor import predict_fusion_prob


SENSITIVE = {"READ_SMS", "READ_CONTACTS", "RECORD_AUDIO", "READ_CALL_LOG"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="artifacts/app")
    parser.add_argument("--package-name", required=True)
    parser.add_argument("--text", default="")
    parser.add_argument("--permissions", default="")
    parser.add_argument("--behavior-flags", default="")
    args = parser.parse_args()

    perms = [v for v in args.permissions.split("|") if v]
    behaviors = [v for v in args.behavior_flags.split("|") if v]
    physical_x = np.array([[len(args.package_name), len(perms), sum(1 for p in perms if p in SENSITIVE), len(behaviors)]], dtype=float)
    p = float(predict_fusion_prob(args.model_dir, [args.text], physical_x)[0])
    print(json.dumps({"is_fraud": p >= 0.6, "risk_score": round(p, 4)}, ensure_ascii=False))

