import csv
import os
import matplotlib.pyplot as plt


RESULTS_DIR = "results"
PLOTS_DIR = "plots"


def read_csv_rows(path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def to_float(value, default=0.0):
    try:
        return float(value)
    except:
        return default


def plot_history_file(history_path):
    rows = read_csv_rows(history_path)
    if not rows:
        return

    run_name = os.path.basename(history_path).replace("_history.csv", "")
    epochs = [int(r["epoch"]) for r in rows]
    train_loss = [to_float(r["train_loss"]) for r in rows]
    val_loss = [to_float(r["val_loss"]) for r in rows]
    train_acc = [to_float(r["train_acc"]) for r in rows]
    val_acc = [to_float(r["val_acc"]) for r in rows]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_loss, label="Train Loss")
    plt.plot(epochs, val_loss, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{run_name} - Loss Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, f"{run_name}_loss.png"))
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_acc, label="Train Accuracy")
    plt.plot(epochs, val_acc, label="Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"{run_name} - Accuracy Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, f"{run_name}_accuracy.png"))
    plt.close()


def make_final_comparison():
    test_results_path = os.path.join(RESULTS_DIR, "test_results.csv")
    if not os.path.exists(test_results_path):
        print("test_results.csv not found.")
        return

    rows = read_csv_rows(test_results_path)

    # آخرین occurrence هر run_name را نگه می‌داریم
    latest = {}
    for row in rows:
        latest[row["run_name"]] = row

    rows = list(latest.values())

    wanted_order = [
        "resnet_no_ls",
        "resnet_ls",
        "cnn_baseline",
        "kd_cnn_ls_teacher",
        "transfer_freeze",
        "transfer_finetune",
        "kd_mobilenet",
    ]

    ordered_rows = []
    seen = set()
    for name in wanted_order:
        for row in rows:
            if row["run_name"] == name:
                ordered_rows.append(row)
                seen.add(name)

    for row in rows:
        if row["run_name"] not in seen:
            ordered_rows.append(row)

    labels = [r["run_name"] for r in ordered_rows]
    accs = [to_float(r["test_accuracy"]) for r in ordered_rows]

    plt.figure(figsize=(10, 5))
    plt.bar(labels, accs)
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Test Accuracy")
    plt.title("Final Accuracy Comparison")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "final_accuracy_bar.png"))
    plt.close()

    flops_labels = []
    flops_values = []

    for r in ordered_rows:
        flops_text = r["flops_or_macs"]
        value = None

        if "MMac" in flops_text:
            value = float(flops_text.replace("MMac", "").strip())
        elif "GMac" in flops_text:
            value = float(flops_text.replace("GMac", "").strip()) * 1000.0

        if value is not None:
            flops_labels.append(r["run_name"])
            flops_values.append(value)

    if flops_labels:
        plt.figure(figsize=(10, 5))
        plt.bar(flops_labels, flops_values)
        plt.xticks(rotation=30, ha="right")
        plt.ylabel("MACs (converted to MMac)")
        plt.title("Final Complexity Comparison")
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "final_flops_bar.png"))
        plt.close()

    comparison_csv = os.path.join(RESULTS_DIR, "final_comparison.csv")
    with open(comparison_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "run_name",
            "experiment",
            "model",
            "test_accuracy",
            "flops_or_macs",
            "trainable_params",
            "save_path",
        ])
        for r in ordered_rows:
            writer.writerow([
                r["run_name"],
                r["experiment"],
                r["model"],
                r["test_accuracy"],
                r["flops_or_macs"],
                r["trainable_params"],
                r["save_path"],
            ])

    print(f"Saved: {comparison_csv}")


def main():
    ensure_dir(PLOTS_DIR)

    for file_name in os.listdir(RESULTS_DIR):
        if file_name.endswith("_history.csv"):
            plot_history_file(os.path.join(RESULTS_DIR, file_name))

    make_final_comparison()
    print("All plots generated in /plots")


if __name__ == "__main__":
    main()