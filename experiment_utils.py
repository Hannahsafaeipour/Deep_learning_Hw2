"""Helpers for experiment setup, reporting, and model complexity."""

from __future__ import annotations

import csv
import os
from typing import Any

import torch
import torch.nn as nn
import torchvision.models as tv_models

from models.CNN import MNIST_CNN, SimpleCNN
from models.MLP import MLP
from models.ResNet import BasicBlock, ResNet
from models.VGG import VGG
from models.mobilenet import MobileNetV2
from parameters import ExperimentConfig


def resolve_device(config: ExperimentConfig) -> torch.device:
    """Pick the best available runtime device."""

    if torch.cuda.is_available():
        return torch.device(config.device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def requires_pretrained_pipeline(config: ExperimentConfig) -> bool:
    """Whether the experiment uses ImageNet-pretrained backbones."""

    return config.experiment in {"transfer_resize_freeze", "transfer_conv_finetune"}


def build_model(config: ExperimentConfig) -> nn.Module:
    """Construct the model requested by the current config."""

    if requires_pretrained_pipeline(config):
        return build_transfer_model(config)

    if config.model == "mlp":
        return MLP(
            input_size=config.input_size,
            hidden_sizes=config.hidden_sizes,
            num_classes=config.num_classes,
            dropout=config.dropout,
        )
    if config.model == "cnn":
        if config.dataset == "mnist":
            return MNIST_CNN(norm=nn.BatchNorm2d, num_classes=config.num_classes)
        return SimpleCNN(num_classes=config.num_classes)
    if config.model == "vgg":
        return VGG(dept=config.vgg_depth, num_class=config.num_classes)
    if config.model == "resnet":
        return ResNet(BasicBlock, config.resnet_layers, num_classes=config.num_classes)
    if config.model == "mobilenet":
        return MobileNetV2(num_classes=config.num_classes)

    raise ValueError(f"Unknown model: {config.model}")


def build_transfer_model(config: ExperimentConfig) -> nn.Module:
    """Build a pretrained ImageNet backbone adapted for CIFAR-10."""

    if config.dataset != "cifar10":
        raise ValueError("Transfer-learning experiments are implemented for CIFAR-10 only.")

    if config.model == "resnet":
        model = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, config.num_classes)
        if config.experiment == "transfer_resize_freeze":
            if config.freeze_backbone:
                for name, parameter in model.named_parameters():
                    if not name.startswith("fc"):
                        parameter.requires_grad = False
        else:
            old_conv = model.conv1
            model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            with torch.no_grad():
                model.conv1.weight.copy_(old_conv.weight[:, :, 2:5, 2:5])
            model.maxpool = nn.Identity()
        return model

    if config.model == "vgg":
        model = tv_models.vgg16(weights=tv_models.VGG16_Weights.DEFAULT)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, config.num_classes)
        if config.experiment == "transfer_resize_freeze":
            if config.freeze_backbone:
                for name, parameter in model.named_parameters():
                    if not name.startswith("classifier.6"):
                        parameter.requires_grad = False
        else:
            old_conv = model.features[0]
            model.features[0] = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)
            with torch.no_grad():
                model.features[0].weight.copy_(old_conv.weight[:, :, 2:5, 2:5])
                if old_conv.bias is not None and model.features[0].bias is not None:
                    model.features[0].bias.copy_(old_conv.bias)
        return model

    raise ValueError("Transfer-learning experiments support only resnet or vgg backbones.")


def build_teacher_model(config: ExperimentConfig, device: torch.device) -> nn.Module:
    """Load the teacher ResNet checkpoint for distillation experiments."""

    teacher_config = ExperimentConfig(
        **{**config.__dict__, "experiment": "baseline", "model": "resnet", "dataset": "cifar10"}
    )
    teacher = build_model(teacher_config).to(device)
    state_dict = torch.load(config.teacher_checkpoint, map_location=device)
    teacher.load_state_dict(state_dict)
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad = False
    return teacher


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""

    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def compute_complexity(model: nn.Module, config: ExperimentConfig, device: torch.device) -> tuple[str, int]:
    """Compute FLOPs when ptflops is available and always report trainable params."""

    input_res = (1, 28, 28) if config.dataset == "mnist" else (3, config.resize_to, config.resize_to)
    if not requires_pretrained_pipeline(config) and config.dataset == "cifar10":
        input_res = (3, 32, 32)

    params = count_parameters(model)

    try:
        from ptflops import get_model_complexity_info

        original_device = next(model.parameters()).device
        model_cpu = model.to("cpu")
        macs, _ = get_model_complexity_info(
            model_cpu,
            input_res,
            as_strings=True,
            print_per_layer_stat=False,
            verbose=False,
        )
        model.to(original_device if original_device.type != "mps" else device)
        return macs, params
    except Exception:
        return "unavailable (install ptflops)", params


def append_result_row(path: str, row: dict[str, Any]) -> None:
    """Append one experiment row to a CSV file."""

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    file_exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
