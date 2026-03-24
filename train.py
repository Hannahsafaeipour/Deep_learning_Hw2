"""Training utilities for baseline, transfer-learning, and distillation experiments."""

from __future__ import annotations

import copy
import csv
import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from experiment_utils import append_result_row, compute_complexity, requires_pretrained_pipeline
from parameters import ExperimentConfig


def get_transforms(config: ExperimentConfig, train: bool = True) -> transforms.Compose:
    """Create dataset transforms for the selected experiment."""

    if config.dataset == "mnist":
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(config.mean, config.std),
            ]
        )

    normalize_mean = config.pretrained_mean if requires_pretrained_pipeline(config) else config.mean
    normalize_std = config.pretrained_std if requires_pretrained_pipeline(config) else config.std

    tfms: list[transforms.Compose | transforms.Resize | transforms.RandomCrop | transforms.RandomHorizontalFlip | transforms.ToTensor | transforms.Normalize] = []

    if requires_pretrained_pipeline(config) and config.experiment == "transfer_resize_freeze":
        tfms.append(transforms.Resize((config.resize_to, config.resize_to)))

    if train:
        if requires_pretrained_pipeline(config) and config.experiment == "transfer_resize_freeze":
            tfms.extend(
                [
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomResizedCrop(config.resize_to, scale=(0.8, 1.0)),
                ]
            )
        else:
            tfms.extend([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()])

    tfms.extend([transforms.ToTensor(), transforms.Normalize(normalize_mean, normalize_std)])
    return transforms.Compose(tfms)


def get_loaders(config: ExperimentConfig) -> tuple[DataLoader, DataLoader]:
    """Build training and validation loaders."""

    train_tf = get_transforms(config, train=True)
    val_tf = get_transforms(config, train=False)

    if config.dataset == "mnist":
        train_ds = datasets.MNIST(config.data_dir, train=True, download=True, transform=train_tf)
        val_ds = datasets.MNIST(config.data_dir, train=False, download=True, transform=val_tf)
    else:
        train_ds = datasets.CIFAR10(config.data_dir, train=True, download=True, transform=train_tf)
        val_ds = datasets.CIFAR10(config.data_dir, train=False, download=True, transform=val_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )
    return train_loader, val_loader


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    config: ExperimentConfig,
) -> torch.Tensor:
    """Compute KD loss for standard and teacher-true-class-only variants."""

    ce_loss = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)(student_logits, labels)
    temperature = config.kd_temperature

    if config.experiment == "distill_mobilenet":
        teacher_probs = torch.softmax(teacher_logits / temperature, dim=1)
        true_class_prob = teacher_probs.gather(1, labels.unsqueeze(1))
        smoothed_targets = (1.0 - true_class_prob) / (config.num_classes - 1)
        soft_targets = smoothed_targets.repeat(1, config.num_classes)
        soft_targets.scatter_(1, labels.unsqueeze(1), true_class_prob)
        kd_loss = F.kl_div(
            F.log_softmax(student_logits / temperature, dim=1),
            soft_targets,
            reduction="batchmean",
        ) * (temperature**2)
    else:
        kd_loss = F.kl_div(
            F.log_softmax(student_logits / temperature, dim=1),
            F.softmax(teacher_logits / temperature, dim=1),
            reduction="batchmean",
        ) * (temperature**2)

    return config.kd_alpha * kd_loss + (1.0 - config.kd_alpha) * ce_loss


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    log_interval: int,
    teacher_model: Optional[nn.Module],
    config: ExperimentConfig,
) -> tuple[float, float]:
    """Run one epoch of training."""

    model.train()
    total_loss, correct, total_samples = 0.0, 0, 0

    for batch_idx, (imgs, labels) in enumerate(loader):
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        student_logits = model(imgs)

        if teacher_model is not None:
            with torch.no_grad():
                teacher_logits = teacher_model(imgs)
            loss = distillation_loss(student_logits, teacher_logits, labels, config)
        else:
            loss = criterion(student_logits, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        correct += student_logits.argmax(1).eq(labels).sum().item()
        total_samples += imgs.size(0)

        if (batch_idx + 1) % log_interval == 0:
            print(
                f"  [{batch_idx + 1}/{len(loader)}] "
                f"loss: {total_loss / total_samples:.4f}  acc: {correct / total_samples:.4f}"
            )

    return total_loss / total_samples, correct / total_samples


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate a model on the validation split."""

    model.eval()
    total_loss, correct, total_samples = 0.0, 0, 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        loss = criterion(logits, labels)

        total_loss += loss.item() * imgs.size(0)
        correct += logits.argmax(1).eq(labels).sum().item()
        total_samples += imgs.size(0)

    return total_loss / total_samples, correct / total_samples


def _save_history(history_rows: list[list[float]], config: ExperimentConfig) -> str:
    """Persist epoch history for later plotting/reporting."""

    os.makedirs("results", exist_ok=True)
    history_path = os.path.join("results", f"{config.run_name}_history.csv")
    with open(history_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
        writer.writerows(history_rows)
    return history_path


def run_training(
    model: nn.Module,
    config: ExperimentConfig,
    device: torch.device,
    teacher_model: Optional[nn.Module] = None,
) -> dict[str, object]:
    """Train a model and return summary metadata."""

    os.makedirs("results", exist_ok=True)
    train_loader, val_loader = get_loaders(config)

    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    best_acc = 0.0
    best_weights: Optional[dict[str, torch.Tensor]] = None
    history_rows: list[list[float]] = []

    for epoch in range(1, config.epochs + 1):
        print(f"\nEpoch {epoch}/{config.epochs}")
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            config.log_interval,
            teacher_model,
            config,
        )
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step()

        print(f"  Train loss: {train_loss:.4f}  acc: {train_acc:.4f}")
        print(f"  Val   loss: {val_loss:.4f}  acc: {val_acc:.4f}")

        history_rows.append(
            [epoch, round(train_loss, 6), round(train_acc, 6), round(val_loss, 6), round(val_acc, 6)]
        )

        if val_acc > best_acc:
            best_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, config.save_path)
            print(f"  Saved best model to {config.save_path} (val_acc={best_acc:.4f})")

    if best_weights is not None:
        model.load_state_dict(best_weights)

    history_path = _save_history(history_rows, config)
    flops, params = compute_complexity(model, config, device)
    summary_row = {
        "run_name": config.run_name,
        "experiment": config.experiment,
        "dataset": config.dataset,
        "model": config.model,
        "epochs": config.epochs,
        "batch_size": config.batch_size,
        "learning_rate": config.learning_rate,
        "label_smoothing": config.label_smoothing,
        "teacher_checkpoint": config.teacher_checkpoint,
        "kd_alpha": config.kd_alpha,
        "kd_temperature": config.kd_temperature,
        "best_val_accuracy": round(best_acc, 6),
        "flops_or_macs": flops,
        "trainable_params": params,
        "save_path": config.save_path,
        "history_path": history_path,
    }
    append_result_row(os.path.join("results", "summary.csv"), summary_row)

    print(f"\nTraining done. Best val accuracy: {best_acc:.4f}")
    print(f"History saved to: {history_path}")
    print(f"Complexity: {flops}, trainable params: {params}")

    return summary_row
