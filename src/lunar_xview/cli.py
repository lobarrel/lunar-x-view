"""Console entry points."""

from __future__ import annotations

import argparse

from lunar_xview.config import load_config, merge_overrides
from lunar_xview.infer import predict_and_write
from lunar_xview.preprocess import preprocess_region
from lunar_xview.train import train_dual_encoder


def _add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML config",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        nargs="+",
        action="extend",
        default=[],
        help="Dotted overrides, e.g. --set train.batch_size=16 train.epochs=1",
    )


def preprocess(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build compact train/test caches")
    _add_config_args(parser)
    parser.add_argument("--region", choices=["train", "test", "both"], default="both")
    args = parser.parse_args(argv)
    cfg = merge_overrides(load_config(args.config), args.overrides)
    data, tiling, images = cfg["data"], cfg["tiling"], cfg["images"]
    regions = ["train", "test"] if args.region == "both" else [args.region]
    for region in regions:
        preprocess_region(
            root=data["root"],
            region=region,
            cache_dir=data["cache_dir"],
            tile_size=tiling["tile_size"],
            stride=tiling["stride"],
            pano_size=tuple(images["pano_size"]),
            map_filename=data.get("map_filename"),
            metadata_filename=data.get("metadata_filename"),
            labels_filename=data.get("labels_filename", "labels.csv"),
        )


def train(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train dual encoder")
    _add_config_args(parser)
    args = parser.parse_args(argv)
    cfg = merge_overrides(load_config(args.config), args.overrides)
    best = train_dual_encoder(cfg)
    print(f"Best checkpoint: {best}")


def predict(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run retrieval inference")
    _add_config_args(parser)
    parser.add_argument("--region", default="test", choices=["train", "test"])
    args = parser.parse_args(argv)
    cfg = merge_overrides(load_config(args.config), args.overrides)
    out = predict_and_write(cfg, region=args.region)
    print(f"Submission candidate: {out}")


def submit(argv: list[str] | None = None) -> None:
    """Alias of predict focused on writing the Kelvins JSON."""
    predict(argv)


def main() -> None:
    parser = argparse.ArgumentParser(prog="lunar-xview")
    parser.add_argument("command", choices=["preprocess", "train", "predict", "submit"])
    parser.add_argument("rest", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    rest = args.rest
    if rest and rest[0] == "--":
        rest = rest[1:]
    {"preprocess": preprocess, "train": train, "predict": predict, "submit": submit}[
        args.command
    ](rest)


if __name__ == "__main__":
    main()
