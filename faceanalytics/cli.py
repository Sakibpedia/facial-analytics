"""Command line interface for facial-analytics."""

from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

from .cluster import cluster_faces
from .detect import anonymize, detect_faces
from .verify import verify


def _load(path: str) -> np.ndarray:
    image = cv2.imread(path)
    if image is None:
        raise SystemExit(f"could not read image: {path}")
    return image


def main() -> None:
    parser = argparse.ArgumentParser(prog="faceanalytics")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("detect")
    p.add_argument("image")

    p = sub.add_parser("verify")
    p.add_argument("first")
    p.add_argument("second")
    p.add_argument("--threshold", type=float, default=0.85)

    p = sub.add_parser("cluster")
    p.add_argument("images", nargs="+")
    p.add_argument("--k", type=int, required=True)

    p = sub.add_parser("anonymize")
    p.add_argument("image")
    p.add_argument("output")

    args = parser.parse_args()

    if args.command == "detect":
        boxes = detect_faces(_load(args.image))
        print(json.dumps([b.__dict__ for b in boxes]))
    elif args.command == "verify":
        print(json.dumps(verify(_load(args.first), _load(args.second), args.threshold).as_dict()))
    elif args.command == "cluster":
        labels = cluster_faces([_load(p) for p in args.images], args.k)
        print(json.dumps(labels.tolist()))
    elif args.command == "anonymize":
        image = _load(args.image)
        cv2.imwrite(args.output, anonymize(image))
        print(args.output)


if __name__ == "__main__":
    main()
