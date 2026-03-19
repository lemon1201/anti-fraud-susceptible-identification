import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1] / 'src'))

import argparse
import json
import numpy as np

from afsi.inference.fusion_predictor import predict_fusion_prob


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="artifacts/url")
    parser.add_argument("--url", required=True)
    parser.add_argument("--text", default="")
    parser.add_argument("--whois-age-days", type=float, default=0)
    parser.add_argument("--domain-segments", type=float, default=2)
    parser.add_argument("--has-at-symbol", type=float, default=0)
    parser.add_argument("--has-ip-in-domain", type=float, default=0)
    args = parser.parse_args()

    physical_x = np.array(
        [[args.whois_age_days, args.domain_segments, args.has_at_symbol, args.has_ip_in_domain, len(args.url)]],
        dtype=float,
    )
    p = float(predict_fusion_prob(args.model_dir, [args.text], physical_x)[0])
    print(json.dumps({"is_fraud": p >= 0.6, "risk_score": round(p, 4)}, ensure_ascii=False))

