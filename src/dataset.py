import os
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


class MTransformDataset(Dataset):
    """
    Loads pre-computed M-Transform representations stored as .npy files.
    Expected directory structure:

        root/
        ├── class_1/
        │   ├── img001.npy
        │   └── ...
        ├── class_2/
        │   └── ...
    """

    def __init__(self, root_dir: str, train: bool = True, mean: float = 0.43, std: float = 0.21):
        self.samples = []
        self.classes = sorted(
            [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
        )
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}

        for cls_name in self.classes:
            cls_dir = os.path.join(root_dir, cls_name)
            for fname in os.listdir(cls_dir):
                if fname.endswith(".npy"):
                    self.samples.append(
                        (os.path.join(cls_dir, fname), self.class_to_idx[cls_name])
                    )

        self.train = train
        self.mean = mean
        self.std = std

        self.augment = T.Compose([
            T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.2),
        ])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        arr = np.load(path).astype(np.float32)

        # Normalize
        arr = (arr - self.mean) / self.std
        arr = np.expand_dims(arr, axis=0)          # (1, H, W)
        tensor = torch.from_numpy(arr)

        if self.train:
            tensor = self.augment(tensor)

        return tensor, torch.tensor(label, dtype=torch.long)