"""Read the EventTSign test split in CSV order."""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from eventsign.paths import resolve_project_path


LIGHTING = ("Low", "Normal", "High")


class EventSignTestDataset(Dataset):
    def __init__(self, root: str | Path, image_size: int, num_classes: int):
        root = resolve_project_path(root)
        csv_path = root / "test_labels.csv"
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])
        self.samples = []
        required = {"sample_id", "event_path", "split", "lighting", "lighting_id", "class_id"}
        seen_ids, seen_paths = set(), set()
        with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            missing = required - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"{csv_path} is missing columns: {', '.join(sorted(missing))}")
            for line, row in enumerate(reader, start=2):
                if any(not (row.get(key) or "").strip() for key in required):
                    raise ValueError(f"{csv_path}:{line} has empty required fields.")
                if row["split"].strip() != "test":
                    raise ValueError(f"{csv_path}:{line} expected split=test.")
                label, light = int(row["class_id"]), int(row["lighting_id"])
                if not 0 <= label < num_classes:
                    raise ValueError(f"{csv_path}:{line} invalid class_id={label}.")
                if not 0 <= light < len(LIGHTING) or row["lighting"].strip().lower() != LIGHTING[light].lower():
                    raise ValueError(f"{csv_path}:{line} inconsistent lighting or lighting_id.")
                sample_id = row["sample_id"].strip()
                path = root / row["event_path"].strip()
                if sample_id in seen_ids or path in seen_paths:
                    raise ValueError(f"{csv_path}:{line} duplicate sample_id or event_path.")
                seen_ids.add(sample_id)
                seen_paths.add(path)
                self.samples.append((path, label, light))
        if not self.samples:
            raise ValueError(f"No test samples in {csv_path}.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label, light = self.samples[index]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, label, light


def build_test_loader(cfg):
    data = cfg["data"]
    dataset = EventSignTestDataset(
        data["root"], int(data["image_size"]), int(cfg["model"]["num_classes"])
    )
    return DataLoader(
        dataset,
        batch_size=int(data["batch_size"]),
        num_workers=int(data["workers"]),
        shuffle=False,
        drop_last=False,
    )
