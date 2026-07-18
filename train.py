#!/usr/bin/env python3
import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

from src.config import ExperimentConfig
from src.data import CLASS_NAMES, CytologyDataset, build_transforms, collect_samples
from src.engine import evaluate, train_one_epoch
from src.model import EnhancedCNNGATFuzzyModel


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_loaders(train_items, validation_items, config):
    train_transform, validation_transform = build_transforms(config.image_size)
    common = dict(batch_size=config.batch_size, num_workers=config.num_workers, pin_memory=torch.cuda.is_available())
    train_loader = DataLoader(CytologyDataset(train_items, train_transform), shuffle=True, **common)
    validation_loader = DataLoader(CytologyDataset(validation_items, validation_transform), shuffle=False, **common)
    return train_loader, validation_loader


def build_optimizers(model, config):
    backbone = list(model.backbone.parameters())
    other = [parameter for name, parameter in model.named_parameters() if not name.startswith("backbone.")]
    optimizer = torch.optim.AdamW([
        {"params": backbone, "lr": config.backbone_lr},
        {"params": other, "lr": config.head_lr},
    ], weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
    return optimizer, scheduler, scaler


def main():
    parser = argparse.ArgumentParser(description="Train the EfficientNet-B0--GAT--Fuzzy cytology model.")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    config = ExperimentConfig.from_json(args.config)
    if args.dataset_root: config.dataset_root = args.dataset_root
    if args.output_dir: config.output_dir = args.output_dir
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config.save(str(output_dir / "resolved_config.json"))

    seed_everything(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    samples = collect_samples(config.dataset_root)
    paths = [path for path, _ in samples]
    labels = np.asarray([label for _, label in samples])
    splitter = StratifiedKFold(n_splits=config.num_folds, shuffle=True, random_state=config.seed)

    fold_rows, history_rows, reports = [], [], []
    for fold, (train_indices, validation_indices) in enumerate(splitter.split(paths, labels), start=1):
        train_items = [samples[index] for index in train_indices]
        validation_items = [samples[index] for index in validation_indices]
        train_loader, validation_loader = make_loaders(train_items, validation_items, config)
        model = EnhancedCNNGATFuzzyModel(num_classes=len(CLASS_NAMES), pretrained=config.pretrained).to(device)
        optimizer, scheduler, scaler = build_optimizers(model, config)

        best_state, best_accuracy, best_epoch, stale_epochs = None, -1.0, 0, 0
        for epoch in range(1, config.epochs + 1):
            train_loss, train_accuracy = train_one_epoch(
                model, train_loader, optimizer, scaler, device, torch.cuda.is_available(),
                config.label_smoothing, config.fuzzy_reward,
            )
            metrics, _, _, _ = evaluate(model, validation_loader, device, config.label_smoothing, config.fuzzy_reward)
            scheduler.step(metrics["accuracy"])
            history_rows.append({"fold": fold, "epoch": epoch, "train_loss": train_loss, "train_acc": train_accuracy, **{f"val_{k}": v for k, v in metrics.items()}})
            print(f"Fold {fold} | epoch {epoch:02d} | train_acc={train_accuracy:.4f} | val_acc={metrics['accuracy']:.4f} | val_f1={metrics['f1_macro']:.4f}")

            if metrics["accuracy"] > best_accuracy:
                best_state = copy.deepcopy(model.state_dict())
                best_accuracy, best_epoch, stale_epochs = metrics["accuracy"], epoch, 0
            else:
                stale_epochs += 1
            if stale_epochs >= config.patience:
                break

        if best_state is None:
            raise RuntimeError("Training completed without a valid checkpoint.")
        model.load_state_dict(best_state)
        metrics, targets, predictions, _ = evaluate(model, validation_loader, device, config.label_smoothing, config.fuzzy_reward)
        torch.save(best_state, output_dir / f"best_model_fold_{fold}.pt")
        pd.DataFrame(confusion_matrix(targets, predictions), index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(output_dir / f"confusion_matrix_fold_{fold}.csv")
        reports.append(f"FOLD {fold}\n" + classification_report(targets, predictions, target_names=CLASS_NAMES, digits=4, zero_division=0))
        fold_rows.append({"fold": fold, "best_epoch": best_epoch, **{k: v for k, v in metrics.items() if k != "loss"}, "n_train": len(train_items), "n_val": len(validation_items)})

    fold_frame = pd.DataFrame(fold_rows)
    history_frame = pd.DataFrame(history_rows)
    summary = pd.DataFrame([{
        "accuracy_mean": fold_frame["accuracy"].mean(),
        "accuracy_std": fold_frame["accuracy"].std(ddof=0),
        "precision_macro_mean": fold_frame["precision_macro"].mean(),
        "recall_macro_mean": fold_frame["recall_macro"].mean(),
        "f1_macro_mean": fold_frame["f1_macro"].mean(),
    }])
    fold_frame.to_csv(output_dir / "fold_metrics.csv", index=False)
    history_frame.to_csv(output_dir / "training_history.csv", index=False)
    summary.to_csv(output_dir / "summary_metrics.csv", index=False)
    (output_dir / "classification_reports.txt").write_text("\n\n".join(reports), encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
