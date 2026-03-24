"""Main entry point for assignment experiments."""

from __future__ import annotations

import random
import ssl

import numpy as np
import torch

from experiment_utils import build_model, build_teacher_model, resolve_device
from parameters import ExperimentConfig, get_params
from test import run_test
from train import run_training


ssl._create_default_https_context = ssl._create_unverified_context


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def validate_config(config: ExperimentConfig) -> None:
    """Catch unsupported experiment combinations early."""

    if config.experiment in {"transfer_resize_freeze", "transfer_conv_finetune"}:
        if config.dataset != "cifar10":
            raise ValueError("Transfer-learning experiments are supported only on CIFAR-10.")
        if config.model not in {"resnet", "vgg"}:
            raise ValueError("Transfer-learning experiments require --model resnet or --model vgg.")

    if config.experiment == "distill_cnn" and config.model != "cnn":
        raise ValueError("Use --model cnn with --experiment distill_cnn.")

    if config.experiment == "distill_mobilenet" and config.model != "mobilenet":
        raise ValueError("Use --model mobilenet with --experiment distill_mobilenet.")

    if config.experiment in {"distill_cnn", "distill_mobilenet"} and config.dataset != "cifar10":
        raise ValueError("Distillation experiments are supported only on CIFAR-10.")


def main() -> None:
    """Run the selected training/evaluation workflow."""

    config = get_params()
    validate_config(config)
    set_seed(config.seed)

    device = resolve_device(config)
    print(f"Seed set to: {config.seed}")
    print(f"Dataset: {config.dataset}  |  Model: {config.model}  |  Experiment: {config.experiment}")
    print(f"Using device: {device}")
    print(f"Checkpoint path: {config.save_path}")

    model = build_model(config).to(device)
    print(model.__class__.__name__)

    teacher_model = None
    if config.experiment in {"distill_cnn", "distill_mobilenet"}:
        teacher_model = build_teacher_model(config, device)
        print(f"Loaded teacher checkpoint: {config.teacher_checkpoint}")

    if config.mode in {"train", "both"}:
        run_training(model, config, device, teacher_model=teacher_model)

    if config.mode in {"test", "both"}:
        run_test(model, config, device)


if __name__ == "__main__":
    main()
