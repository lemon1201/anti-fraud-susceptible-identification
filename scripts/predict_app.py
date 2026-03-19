import argparse
import json
import numpy as np

from afsi.ml.fusion_models import load_bundle, predict_with_bundle


SENSITIVE = {"READ_SMS", "READ_CONTACTS", "RECORD_AUDIO", "READ_CALL_LOG"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="artifacts/app")
    parser.add_argument("--package-name", required=True)
    parser.add_argument("--text", default="")
    parser.add_argument("--permissions", default="")
    parser.add_argument("--behavior-flags", default="")
    args = parser.parse_args()

    perms = [v for v in args.permissions.split("|") if v]
    behaviors = [v for v in args.behavior_flags.split("|") if v]
    physical_x = np.array(
        [[len(args.package_name), len(perms), sum(1 for p in perms if p in SENSITIVE), len(behaviors)]],
        dtype=float,
    )

    bundle = load_bundle(args.model_dir)
    p = float(predict_with_bundle(bundle, [args.text], physical_x)[0])
    out = {"is_fraud": p >= 0.6, "risk_score": round(p, 4)}
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
