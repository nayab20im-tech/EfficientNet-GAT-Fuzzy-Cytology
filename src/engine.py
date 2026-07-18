from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def _objective(outputs, labels, label_smoothing: float, fuzzy_reward: float):
    cross_entropy = F.cross_entropy(outputs["logits"], labels, label_smoothing=label_smoothing)
    true_fuzzy = outputs["fuzzy_scores"].gather(1, labels.unsqueeze(1)).mean()
    return cross_entropy - fuzzy_reward * true_fuzzy


def train_one_epoch(model, loader, optimizer, scaler, device, use_amp: bool, label_smoothing: float, fuzzy_reward: float):
    model.train()
    total_loss = 0.0
    targets: List[int] = []
    predictions: List[int] = []

    for images, labels, _ in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            outputs = model(images)
            loss = _objective(outputs, labels, label_smoothing, fuzzy_reward)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * images.size(0)
        targets.extend(labels.detach().cpu().tolist())
        predictions.extend(outputs["prediction"].detach().cpu().tolist())

    return total_loss / len(loader.dataset), accuracy_score(targets, predictions)


@torch.no_grad()
def evaluate(model, loader, device, label_smoothing: float, fuzzy_reward: float):
    model.eval()
    total_loss = 0.0
    targets: List[int] = []
    predictions: List[int] = []
    paths: List[str] = []

    for images, labels, batch_paths in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = _objective(outputs, labels, label_smoothing, fuzzy_reward)
        total_loss += loss.item() * images.size(0)
        targets.extend(labels.cpu().tolist())
        predictions.extend(outputs["prediction"].cpu().tolist())
        paths.extend(batch_paths)

    precision, recall, f1, _ = precision_recall_fscore_support(
        targets, predictions, average="macro", zero_division=0
    )
    metrics = {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy_score(targets, predictions),
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
    }
    return metrics, targets, predictions, paths
