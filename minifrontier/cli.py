"""Public commands for training, data preparation and inference."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from importlib import import_module

from minifrontier import __version__

# These commands own their parsers. Loading only the selected module keeps CLI
# discovery available without CUDA, training dependencies or a model import.
_MODULE_COMMANDS = {
    "mf1": ("commands.minifrontier1", "train and evaluate the MiniFrontier 1.x family"),
    "inkling2": ("commands.inkling2", "train, resume and benchmark MiniInkling-2"),
    "quickstart": ("commands.quickstart", "run the offline end-to-end training example"),
    "prepare-public-data": (
        "data.public_sources",
        "sample pinned public sources with a storage budget",
    ),
    "train": ("training.train", "train or resume a source model"),
    "train-draft": ("training.train_draft", "adapt a target-bound Kimi, Qwen or DSpark draft"),
    "generate": ("inference.cli", "generate text from a local checkpoint"),
}


def main(argv: Sequence[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in _MODULE_COMMANDS:
        module, _ = _MODULE_COMMANDS[argv[0]]
        import_module(f"minifrontier.{module}").main(argv[1:])
        return

    parser = argparse.ArgumentParser(prog="minifrontier", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, (_, description) in _MODULE_COMMANDS.items():
        commands.add_parser(name, help=description)
    models = commands.add_parser("models", help="show current model status and configurations")
    models.add_argument("--manifest", help="model catalog JSON; defaults to the bundled catalog")
    models.add_argument(
        "--count-backbones",
        action="store_true",
        help="instantiate implemented models on CPU and count parameters",
    )
    commands.add_parser("doctor", help="inspect the local GPU environment")

    diagnostics = commands.add_parser(
        "prepare-diagnostics", help="build the separate K0/Q0/D0 diagnostics corpus"
    )
    diagnostics.add_argument("--output", required=True)
    diagnostics.add_argument("--seed", type=int, default=142)
    diagnostics.add_argument("--images", type=int, default=256)
    diagnostics.add_argument("--texts", type=int, default=2048)

    tokenizers = commands.add_parser(
        "prepare-tokenizers", help="compare 32K/64K tokenizers on identical bytes"
    )
    tokenizers.add_argument("--corpus-root", required=True)
    tokenizers.add_argument("--output", required=True)
    tokenizers.add_argument("--byte-budget", type=int, default=64 * 1024**2)

    encode = commands.add_parser("encode-data", help="encode text or native multimodal corpora")
    encode.add_argument("--corpus-root", required=True)
    encode.add_argument("--tokenizer-path", required=True)
    encode.add_argument("--output", required=True)
    encode.add_argument("--max-length", type=int, default=4096)
    encode.add_argument(
        "--family", choices=["minikimik3", "miniqwen4", "minideepseekv4", "minideepseekv41"]
    )
    encode.add_argument("--media-root")
    encode.add_argument("--max-features", type=int, default=256)
    encode.add_argument(
        "--text-encoding", help="reuse a verified standalone text encoding with native media"
    )
    encode.add_argument("--max-gib", type=float, help="hard cap for newly written encoded files")
    encode.add_argument(
        "--reuse-encoding", help="reuse verified prior standalone text document spans"
    )
    encode.add_argument(
        "--compact-metadata",
        action="store_true",
        help="keep text in the canonical corpus; write only text identity and provenance",
    )
    encode.add_argument(
        "--min-pixels", type=int, help="explicit Qwen/DeepSeek native resize lower bound"
    )

    encode.add_argument("--model-vocab-size", type=int, default=65536)

    tasks = commands.add_parser(
        "prepare-rl-data", help="generate tasks with verifiable arithmetic rewards"
    )
    tasks.add_argument("--output", required=True)
    tasks.add_argument("--count", type=int, default=10000)
    tasks.add_argument("--seed", type=int, default=42)

    data = commands.add_parser(
        "prepare-data", help="build a reproducible educational training corpus"
    )
    data.add_argument("--output", required=True)
    data.add_argument("--pretrain-rows", type=int, default=60000)
    data.add_argument("--sft-rows", type=int, default=30000)
    data.add_argument("--dpo-rows", type=int, default=10000)
    data.add_argument("--sequence-length", type=int, default=256)
    data.add_argument("--vocab-size", type=int, default=65536)
    data.add_argument("--seed", type=int, default=42)
    data.add_argument("--revision")
    data.add_argument(
        "--sampling",
        choices=["reservoir", "prefix"],
        default="reservoir",
        help="reservoir reads the full source for an unbiased sample; prefix is for smoke tests",
    )

    demo = commands.add_parser("demo", help="serve the local browser demo")
    demo.add_argument("--root", default="outputs")
    demo.add_argument(
        "--default-stage", default="formal", help="initial checkpoint stage, e.g. sft"
    )
    demo.add_argument("--host", default="127.0.0.1")
    demo.add_argument("--port", type=int, default=7860)
    devices = demo.add_mutually_exclusive_group()
    devices.add_argument("--device", default="cpu", help="CPU or a visible CUDA device")
    devices.add_argument("--gpu", type=int, help="physical GPU index from nvidia-smi; use one GPU")
    demo.add_argument(
        "--include-experiments",
        action="store_true",
        help="enable a separate browser view for unassessed acceptance checkpoints",
    )
    demo.add_argument(
        "--experiment-root",
        dest="experiment_roots",
        action="append",
        help="current experiment directory relative to --root; repeat for multiple groups; "
        "other acceptance runs appear only in history",
    )

    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    if command == "doctor":
        from minifrontier.hardware import print_doctor

        print_doctor()
    elif command == "models":
        from minifrontier.catalog import default_manifest_path, inspect_current_models

        catalog = inspect_current_models(
            args["manifest"] or default_manifest_path(), count_backbones=args["count_backbones"]
        )
        print(json.dumps(catalog, ensure_ascii=False, indent=2))
    elif command == "prepare-diagnostics":
        from minifrontier.data.diagnostics import build_diagnostics

        print(json.dumps(build_diagnostics(**args), indent=2))
    elif command == "prepare-tokenizers":
        from minifrontier.data.corpus import compare_tokenizers

        print(json.dumps(compare_tokenizers(**args), indent=2))
    elif command == "encode-data":
        if args["family"]:
            from minifrontier.data.native import encode_native

            if args.pop("reuse_encoding") is not None or args.pop("compact_metadata"):
                encode.error(
                    "--reuse-encoding and --compact-metadata require standalone text encoding"
                )
            encoded = encode_native(**args)
        else:
            from minifrontier.data.corpus import encode_corpus

            if args["text_encoding"] is not None or args["min_pixels"] is not None:
                encode.error("--text-encoding and --min-pixels require --family")
            for key in (
                "family",
                "media_root",
                "max_features",
                "model_vocab_size",
                "text_encoding",
                "min_pixels",
            ):
                args.pop(key)
            encoded = encode_corpus(**args)
        print(json.dumps(encoded, indent=2))
    elif command == "prepare-rl-data":
        from minifrontier.training.rollouts import prepare_tasks

        prepare_tasks(**args)
    elif command == "prepare-data":
        from minifrontier.data import prepare_data

        prepare_data(**args)
    elif command == "demo":
        from minifrontier.inference.demo import serve

        serve(**args)
