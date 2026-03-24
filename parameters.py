"""Argument parsing and experiment configuration."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field


@dataclass
class ExperimentConfig:
    """Container for all experiment settings."""

    mode: str
    experiment: str
    dataset: str
    model: str
    epochs: int
    batch_size: int
    learning_rate: float
    device: str
    num_workers: int
    label_smoothing: float
    save_path: str
    run_name: str
    teacher_checkpoint: str
    kd_alpha: float
    kd_temperature: float
    resize_to: int
    freeze_backbone: bool
    data_dir: str = "./data"
    weight_decay: float = 1e-4
    seed: int = 42
    log_interval: int = 100
    num_classes: int = 10
    hidden_sizes: list[int] = field(default_factory=lambda: [512, 256, 128])
    dropout: float = 0.3
    vgg_depth: str = "16"
    resnet_layers: list[int] = field(default_factory=lambda: [2, 2, 2, 2])
    input_size: int = 3072
    mean: tuple[float, ...] = (0.4914, 0.4822, 0.4465)
    std: tuple[float, ...] = (0.2023, 0.1994, 0.2010)
    pretrained_mean: tuple[float, ...] = (0.485, 0.456, 0.406)
    pretrained_std: tuple[float, ...] = (0.229, 0.224, 0.225)


def _default_save_path(run_name: str, experiment: str, model: str) -> str:
    """Build a checkpoint path that avoids accidental overwrite."""

    return f"{run_name}_{experiment}_{model}.pth"


def get_params() -> ExperimentConfig:
    """Parse CLI arguments into an experiment dataclass."""

    parser = argparse.ArgumentParser(
        description="Transfer learning, label smoothing, and distillation on CIFAR-10 / MNIST"
    )

    parser.add_argument("--mode", choices=["train", "test", "both"], default="both")
    parser.add_argument(
        "--experiment",
        choices=[
            "baseline",
            "transfer_resize_freeze",
            "transfer_conv_finetune",
            "distill_cnn",
            "distill_mobilenet",
        ],
        default="baseline",
        help="Training recipe to run.",
    )
    parser.add_argument("--dataset", choices=["mnist", "cifar10"], default="cifar10")
    parser.add_argument(
        "--model",
        choices=["mlp", "cnn", "vgg", "resnet", "mobilenet"],
        default="resnet",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--vgg_depth", choices=["11", "13", "16", "19"], default="16")
    parser.add_argument(
        "--resnet_layers",
        type=int,
        nargs=4,
        default=[2, 2, 2, 2],
        metavar=("L1", "L2", "L3", "L4"),
        help="Number of blocks per ResNet layer.",
    )
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--run_name", type=str, default="experiment")
    parser.add_argument("--save_path", type=str, default="")
    parser.add_argument(
        "--teacher_checkpoint",
        type=str,
        default="best_teacher_resnet.pth",
        help="Checkpoint used for distillation experiments.",
    )
    parser.add_argument("--kd_alpha", type=float, default=0.7)
    parser.add_argument("--kd_temperature", type=float, default=4.0)
    parser.add_argument("--resize_to", type=int, default=224)
    parser.add_argument(
        "--freeze_backbone",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Freeze pretrained backbone layers when using resized transfer learning.",
    )

    args = parser.parse_args()

    if args.dataset == "mnist":
        input_size = 784
        mean = (0.1307,)
        std = (0.3081,)
    else:
        input_size = 3072
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2023, 0.1994, 0.2010)

    save_path = args.save_path or _default_save_path(args.run_name, args.experiment, args.model)

    return ExperimentConfig(
        mode=args.mode,
        experiment=args.experiment,
        dataset=args.dataset,
        model=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        device=args.device,
        num_workers=args.num_workers,
        label_smoothing=args.label_smoothing,
        save_path=save_path,
        run_name=args.run_name,
        teacher_checkpoint=args.teacher_checkpoint,
        kd_alpha=args.kd_alpha,
        kd_temperature=args.kd_temperature,
        resize_to=args.resize_to,
        freeze_backbone=args.freeze_backbone,
        input_size=input_size,
        mean=mean,
        std=std,
        vgg_depth=args.vgg_depth,
        resnet_layers=args.resnet_layers,
    )
