"""Train U-MicroMamba on the MEGC-2019 composite cohort."""

import argparse
import copy
import os
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml

from meb import core, datasets
from meb.utils import MultiClassF1Score
from megc_tracked import MEGCValidatorTracked
from merge_megc import metric_lines
from vmamba_models import LocalVSSM


def to_float_tensor(img):
    if img.dtype in {
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    }:
        return img / 255.0
    return img


def check_nan_tensor(img):
    if torch.isnan(img).any():
        return torch.zeros_like(img).float()
    return img


TRANSFORMS = {
    "none": None,
    "check_nan": check_nan_tensor,
    "to_float": to_float_tensor,
}

MODELS = {
    "local_vssm": LocalVSSM,
}

OPTIMIZERS = {
    "adam": torch.optim.Adam,
    "adamw": torch.optim.AdamW,
    "sgd": torch.optim.SGD,
}

SCHEDULERS = {
    "cosine_annealing": torch.optim.lr_scheduler.CosineAnnealingLR,
    "step": torch.optim.lr_scheduler.StepLR,
    "none": None,
}


def load_experiment_config(path):
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("The experiment config must contain a YAML mapping")
    return config_path, config


def require_section(config, name):
    section = config.get(name)
    if not isinstance(section, dict):
        raise ValueError(f"Missing or invalid config section: {name}")
    return copy.deepcopy(section)


def build_directions(depths, directions_config):
    if directions_config is None:
        return None
    if not isinstance(directions_config, list):
        raise ValueError("model.directions must be null or a list")

    total_blocks = sum(depths)
    if len(directions_config) == total_blocks:
        return copy.deepcopy(directions_config)
    if len(directions_config) != len(depths):
        raise ValueError(
            "model.directions must have one entry per layer or per block: "
            f"expected {len(depths)} or {total_blocks}, got "
            f"{len(directions_config)}"
        )

    expanded = []
    for depth, layer_directions in zip(depths, directions_config):
        expanded.extend(
            [copy.deepcopy(layer_directions) for _ in range(depth)]
        )
    return expanded


def build_runtime_config(config):
    selection_metric = config.get("validator", {}).get("selection_metric", "uf1")
    if selection_metric not in MEGCValidatorTracked.SELECTION_METRICS:
        raise ValueError("validator.selection_metric must be uf1 or accuracy")
    training = require_section(config, "training")
    model_config = require_section(config, "model")
    optimizer_config = require_section(config, "optimizer")
    scheduler_config = require_section(config, "scheduler")
    criterion_config = require_section(config, "criterion")

    emotion_classes = config.get("emotion_classes")
    if not isinstance(emotion_classes, list) or not emotion_classes:
        raise ValueError("emotion_classes must be a non-empty list")

    depths = model_config.get("depths")
    if not isinstance(depths, list) or not depths:
        raise ValueError("model.depths must be a non-empty list")

    model_name = model_config.pop("name")
    try:
        model_class = MODELS[model_name]
    except KeyError as exc:
        raise ValueError(f"Unsupported model.name: {model_name}") from exc
    model_config["directions"] = build_directions(
        depths, model_config.get("directions")
    )

    optimizer_name = optimizer_config.pop("name")
    try:
        optimizer_class = OPTIMIZERS[optimizer_name]
    except KeyError as exc:
        raise ValueError(f"Unsupported optimizer.name: {optimizer_name}") from exc

    scheduler_name = scheduler_config.pop("name")
    try:
        scheduler_class = SCHEDULERS[scheduler_name]
    except KeyError as exc:
        raise ValueError(f"Unsupported scheduler.name: {scheduler_name}") from exc

    if criterion_config.pop("name") != "cross_entropy":
        raise ValueError("Only criterion.name=cross_entropy is supported")
    class_weights = criterion_config.pop("weight", None)
    if class_weights is not None:
        if len(class_weights) != len(emotion_classes):
            raise ValueError(
                "criterion.weight length must equal emotion_classes length"
            )
        class_weights = [float(value) for value in class_weights]

    device = training["device"]

    def criterion_factory():
        weight = None
        if class_weights is not None:
            weight = torch.tensor(
                class_weights, dtype=torch.float32, device=device
            )
        return torch.nn.CrossEntropyLoss(weight=weight, **criterion_config)

    metrics = []
    for metric_config in config.get("metrics", []):
        metric_config = copy.deepcopy(metric_config)
        metric_name = metric_config.pop("name")
        if metric_name != "multiclass_f1":
            raise ValueError(f"Unsupported metric name: {metric_name}")
        metrics.append(partial(MultiClassF1Score, **metric_config))
    if not metrics:
        raise ValueError("At least one metric must be configured")

    transform_config = config.get("transforms", {})
    train_transform_name = transform_config.get("train_spatial", "check_nan")
    test_transform_name = transform_config.get("test_spatial", "check_nan")
    try:
        train_spatial = TRANSFORMS[train_transform_name]
        test_spatial = TRANSFORMS[test_transform_name]
    except KeyError as exc:
        raise ValueError(f"Unsupported transform: {exc.args[0]}") from exc

    memory_format_name = training.get("memory_format", "contiguous")
    memory_formats = {
        "contiguous": torch.contiguous_format,
        "channels_last": torch.channels_last,
    }
    if memory_format_name not in memory_formats:
        raise ValueError(f"Unsupported training.memory_format: {memory_format_name}")

    if model_config["num_classes"] != len(emotion_classes):
        raise ValueError(
            "model.num_classes must equal emotion_classes length: "
            f"{model_config['num_classes']} != {len(emotion_classes)}"
        )

    attributes = {
        "epochs": training["epochs"],
        "batch_size": training["batch_size"],
        "device": device,
        "action_units": None,
        "num_workers": training["num_workers"],
        "evaluation_fn": metrics,
        "train_transform": {"spatial": train_spatial, "temporal": None},
        "test_transform": {"spatial": test_spatial, "temporal": None},
        "optimizer": partial(optimizer_class, **optimizer_config),
        "scheduler": (
            None
            if scheduler_class is None
            else partial(scheduler_class, **scheduler_config)
        ),
        "model": partial(model_class, **model_config),
        "criterion": criterion_factory,
        "print_loss_interval": training.get("print_loss_interval"),
        "validation_interval": training.get("validation_interval"),
        "weights_name": training.get("weights_name"),
        "channels_last": memory_formats[memory_format_name],
        "loss_scaler": (
            torch.cuda.amp.GradScaler if training.get("amp", False) else None
        ),
    }
    return type("VSSMConfig", (core.Config,), attributes)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=Path(__file__).resolve().parent / "configs" / "submit.yaml",
        help="Path to the YAML experiment config",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Validate and print the config without loading data or training",
    )
    parser.add_argument("--data-root", default=os.environ.get("MEGC_DATA_ROOT", "data"))
    parser.add_argument("--check-data", action="store_true", help="Check input files and cohort sizes")
    parser.add_argument("--output", type=Path, help="New directory for this run")
    return parser.parse_args()


def main():
    args = parse_args()
    config_path, experiment_config = load_experiment_config(args.config)
    experiment = require_section(experiment_config, "experiment")
    runtime_config = build_runtime_config(experiment_config)

    print(f"Using experiment config: {config_path}")
    if args.check_config:
        print(
            yaml.safe_dump(
                experiment_config, allow_unicode=True, sort_keys=False
            )
        )
        print("Config validation passed.")
        return

    dataset_config = require_section(experiment_config, "dataset")
    dataset_name = dataset_config.pop("name")
    if dataset_name != "megc":
        raise ValueError(f"Unsupported dataset.name: {dataset_name}")
    megc = datasets.Megc(root=args.data_root, **dataset_config)
    if sorted(megc.data_frame["emotion"].unique()) != experiment_config["emotion_classes"]:
        raise ValueError("Unexpected MEGC emotion labels or class order")
    summary = megc.data_frame.groupby("dataset").subject.agg(["size", "nunique"])
    print(summary.rename(columns={"size": "samples", "nunique": "subjects"}))
    if args.check_data:
        return

    if torch.device(runtime_config.device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA-enabled PyTorch installation and a visible GPU.")

    validator_config = require_section(experiment_config, "validator")
    validator = MEGCValidatorTracked(
        runtime_config,
        emotion_classes=experiment_config["emotion_classes"],
        **validator_config,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    destination = args.output or Path("runs_megc") / f"{config_path.stem}_{timestamp}"
    destination.mkdir(parents=True, exist_ok=False)
    os.environ["MEGC_RUN_DIR"] = str(destination)
    (destination / "experiment_config.yaml").write_text(
        yaml.safe_dump(experiment_config, sort_keys=False), encoding="utf-8"
    )
    print(f"Run directory: {destination}")
    validator.validate(
        megc.data_frame,
        megc.data,
        seed_n=experiment.get("seed", 1),
        test_subject=experiment.get("test_subject"),
        test_dataset=experiment.get("test_dataset"),
        seed_per_subject=experiment.get("seed_per_subject", False),
    )

    with np.load(destination / "oof_predictions.npz", allow_pickle=False) as predictions:
        summary_text = "\n".join(metric_lines(dict(predictions)))
    (destination / "metrics.txt").write_text(summary_text + "\n", encoding="utf-8")
    print(summary_text)


if __name__ == "__main__":
    main()
