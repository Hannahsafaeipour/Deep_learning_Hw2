"""Evaluation utilities for trained models."""

from __future__ import annotations

import os

import torch
from torch.utils.data import DataLoader
from torchvision import datasets

from experiment_utils import append_result_row, compute_complexity
from parameters import ExperimentConfig
from train import get_transforms


@torch.no_grad()
def run_test(model: torch.nn.Module, config: ExperimentConfig, device: torch.device) -> dict[str, object]:
    """Evaluate the saved checkpoint on the test split."""

    tf = get_transforms(config, train=False)

    if config.dataset == "mnist":
        test_ds = datasets.MNIST(config.data_dir, train=False, download=True, transform=tf)
    else:
        test_ds = datasets.CIFAR10(config.data_dir, train=False, download=True, transform=tf)

    loader = DataLoader(
        test_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )

    if not os.path.exists(config.save_path):
        raise FileNotFoundError(f"Checkpoint not found: {config.save_path}")

    model.load_state_dict(torch.load(config.save_path, map_location=device))
    model.eval()

    correct, total = 0, 0
    class_correct = [0] * config.num_classes
    class_total = [0] * config.num_classes

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        preds = model(imgs).argmax(1)
        correct += preds.eq(labels).sum().item()
        total += imgs.size(0)

        for pred, target in zip(preds, labels):
            target_idx = int(target.item())
            class_correct[target_idx] += int(pred.item() == target_idx)
            class_total[target_idx] += 1

    test_acc = correct / total
    flops, params = compute_complexity(model, config, device)

    print("\n=== Test Results ===")
    print(f"Overall accuracy: {test_acc:.4f}  ({correct}/{total})")
    for class_idx in range(config.num_classes):
        class_acc = class_correct[class_idx] / max(class_total[class_idx], 1)
        print(f"  Class {class_idx}: {class_acc:.4f}  ({class_correct[class_idx]}/{class_total[class_idx]})")

    row = {
        "run_name": config.run_name,
        "experiment": config.experiment,
        "dataset": config.dataset,
        "model": config.model,
        "test_accuracy": round(test_acc, 6),
        "flops_or_macs": flops,
        "trainable_params": params,
        "save_path": config.save_path,
    }
    append_result_row(os.path.join("results", "test_results.csv"), row)
    return row
