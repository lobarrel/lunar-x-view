#!/usr/bin/env python3
"""Retrieve locations for test panoramas and write Kelvins JSON.

Example:
  python scripts/predict.py --config configs/default.yaml --region test \\
      --set infer.checkpoint=runs/dual_encoder/best.pt \\
            infer.output_json=submissions/submission.json
"""

from lunar_xview.cli import predict

if __name__ == "__main__":
    predict()
