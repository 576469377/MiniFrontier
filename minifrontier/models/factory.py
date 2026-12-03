"""One model factory shared by inspection, training and inference."""

from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path

# Each family exports its config and causal LM from its own package.
_MODEL_PREFIXES = {
    "miniqwen4": "MiniQwen4",
    "minikimik3": "MiniKimiK3",
    "minideepseekv4": "MiniDeepSeekV4",
    "minideepseekv41": "MiniDeepSeekV41",
    "minifrontier1": "MiniFrontier1",
    "minifrontier11": "MiniFrontier11",
    "miniinkling2": "MiniInkling2",
}


def model_classes(name):
    if name not in _MODEL_PREFIXES:
        raise ValueError(f"unknown model: {name}")
    package = import_module(f".{name}", __package__)
    prefix = _MODEL_PREFIXES[name]
    return getattr(package, f"{prefix}Config"), getattr(package, f"{prefix}ForCausalLM")


def model_processing(name):
    """Select preprocessing from the same package as the model implementation."""
    _, model_cls = model_classes(name)
    package = model_cls.__module__.rsplit(".", 1)[0]
    return import_module(f"{package}.processing")


def mf_config(values=None, *, model_version=None):
    """Decode the existing MF config schema into its independent versioned class."""
    values = {} if values is None else dict(values)
    version = values.get("model_version", model_version or "1.0-reference-v1")
    if model_version is not None and version != model_version:
        raise ValueError("explicit model version differs from config or parent checkpoint")
    names = {"1.0-reference-v1": "minifrontier1", "1.1-reference-v1": "minifrontier11"}
    if version not in names:
        raise ValueError(f"unknown MF model version: {version}")
    config_cls, _ = model_classes(names[version])
    return config_cls(**values)


def build_model(name, values=None, *, phase=None):
    if phase is None:
        phase = "sparse_pretrain" if name == "minideepseekv41" else "dense_pretrain"
    config_cls, cls = model_classes(name)
    if values is None:
        if name == "minifrontier1":
            return cls(config_cls(), training_phase=phase)
        from minifrontier.catalog import default_manifest_path

        values = json.loads((default_manifest_path().parent / f"{name}.json").read_text())
    elif isinstance(values, (str, Path)):
        values = json.loads(Path(values).read_text())
    values = dict(values)
    for key in ("ple_layer_ids", "compress_ratios"):
        if key in values:
            values[key] = tuple(values[key])
    config = config_cls(**values)
    if name == "minikimik3":
        if phase != "dense_pretrain":
            raise ValueError("Kimi does not use a sparse-indexer stage")
        return cls(config)
    return cls(config, training_phase=phase)


def configure_posttraining(model):
    """Retain learned sparse routing while freezing the discrete index selector."""
    model.indexer_loss_enabled = False
    for name, parameter in model.named_parameters():
        if ".indexer." in name:
            parameter.requires_grad_(False)
