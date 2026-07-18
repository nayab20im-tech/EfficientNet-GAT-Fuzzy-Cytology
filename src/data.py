from pathlib import Path
from typing import List, Sequence, Tuple

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

CLASS_NAMES = [
    "abnormal_Dyskeratotic",
    "abnormal_Koilocytotic",
    "benign_Metaplastic",
    "normal_Parabasal",
    "normal_Superficial_Intermediate",
]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
VALID_EXTENSIONS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def collect_samples(root: str) -> List[Tuple[str, int]]:
    root_path = Path(root)
    missing = [name for name in CLASS_NAMES if not (root_path / name).is_dir()]
    if missing:
        raise FileNotFoundError(f"Missing class folders under {root_path}: {missing}")

    samples: List[Tuple[str, int]] = []
    for class_name in CLASS_NAMES:
        class_dir = root_path / class_name
        for file_path in sorted(class_dir.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in VALID_EXTENSIONS:
                samples.append((str(file_path), CLASS_TO_IDX[class_name]))
    if not samples:
        raise RuntimeError(f"No supported images were found under {root_path}")
    return samples


def build_transforms(image_size: int = 224):
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.08, hue=0.02),
        transforms.ToTensor(),
        normalize,
    ])
    validation_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        normalize,
    ])
    return train_transform, validation_transform


class CytologyDataset(Dataset):
    def __init__(self, items: Sequence[Tuple[str, int]], transform):
        self.items = list(items)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        path, label = self.items[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
        return self.transform(image), label, path
