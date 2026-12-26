"""Evaluate a Hyper-TSign checkpoint on the EventTSign test split."""

from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm

from data import LIGHTING, build_test_loader
from eventsign.paths import resolve_project_path
from models import build_model


DEFAULT_CONFIG = "configs/hyper_tsign.yaml"


def load_weights(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a PyTorch state dictionary or checkpoint.")
    state = checkpoint
    for key in ("model", "state_dict", "model_state_dict"):
        if isinstance(checkpoint.get(key), dict):
            state = checkpoint[key]
            break
    if not state or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError("Expected a complete Hyper-TSign state dictionary.")
    if all(k.startswith("module.") for k in state):
        state = {k.removeprefix("module."): v for k, v in state.items()}
    return state, checkpoint.get("config")


def load_config(path, saved):
    with resolve_project_path(path or DEFAULT_CONFIG).open(encoding="utf-8") as file:
        cfg = yaml.safe_load(file)
    if path is None and isinstance(saved, dict):
        if isinstance(saved.get("model"), dict):
            cfg["model"].update(saved["model"])
        if isinstance(saved.get("data"), dict) and "image_size" in saved["data"]:
            cfg["data"]["image_size"] = saved["data"]["image_size"]
    return cfg


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    counts = torch.zeros(len(LIGHTING), dtype=torch.long)
    correct = torch.zeros_like(counts)
    for images, labels, light in tqdm(loader, desc="Test"):
        logits = model(images.to(device))
        total_loss += F.cross_entropy(logits, labels.to(device), reduction="sum").item()
        matches = logits.argmax(dim=1).cpu() == labels
        counts += torch.bincount(light, minlength=len(LIGHTING))
        correct += torch.bincount(light[matches], minlength=len(LIGHTING))

    count = counts.sum().item()
    accuracy = correct.sum().item() / count
    lighting_accuracy = {"All": accuracy}
    lighting_count = {"All": count}
    for i, name in enumerate(LIGHTING):
        lighting_count[name] = counts[i].item()
        if lighting_count[name]:
            lighting_accuracy[name] = correct[i].item() / lighting_count[name]
    return {
        "loss": total_loss / count,
        "accuracy": accuracy,
        "count": count,
        "lighting_accuracy": lighting_accuracy,
        "lighting_count": lighting_count,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Full Hyper-TSign weights.")
    parser.add_argument("--data-root", help="Directory containing test_labels.csv.")
    parser.add_argument("--config", help="Override model and data settings with a YAML file.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", help="Optional JSON output file.")
    args = parser.parse_args()

    path = resolve_project_path(args.checkpoint)
    weights, saved = load_weights(path)
    cfg = load_config(args.config, saved)
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    device = torch.device(args.device)
    model = build_model(cfg)
    model.load_state_dict(weights, strict=True)
    del weights
    model.to(device)
    metrics = evaluate(model, build_test_loader(cfg), device)
    result = {"checkpoint": str(path), "split": "test", "metrics": metrics}
    report = json.dumps(result, indent=2, allow_nan=False)
    print(report)
    if args.output:
        output = resolve_project_path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
