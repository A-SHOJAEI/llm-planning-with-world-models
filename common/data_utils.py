"""Common data utilities for loading and preprocessing datasets."""

import os
import random
import logging
from pathlib import Path
from typing import Optional, List

import numpy as np
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


def seed_everything(seed: int = 42):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


class VideoDataset(Dataset):
    """Generic video dataset that loads sequences from .pt, .npy, or frame dirs."""

    def __init__(
        self,
        data_path: str,
        seq_len: int = 16,
        image_size: int = 64,
        split: str = "train",
        transform: Optional[callable] = None,
    ):
        self.data_path = Path(data_path)
        self.seq_len = seq_len
        self.image_size = image_size
        self.split = split
        self.transform = transform
        self.samples: List = []
        self._load_index()

    def _load_index(self):
        split_path = self.data_path / self.split
        if not split_path.exists():
            split_path = self.data_path

        pt_files = sorted(split_path.glob("*.pt"))
        if pt_files:
            self.samples = pt_files
            self.load_mode = "pt"
            return

        npy_files = sorted(split_path.glob("*.npy"))
        if npy_files:
            self.samples = npy_files
            self.load_mode = "npy"
            return

        dirs = sorted([d for d in split_path.iterdir() if d.is_dir()])
        if dirs:
            self.samples = dirs
            self.load_mode = "frames"
            return

        logger.warning(f"No data found at {split_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> torch.Tensor:
        if self.load_mode == "pt":
            video = torch.load(self.samples[idx], weights_only=True)
        elif self.load_mode == "npy":
            video = torch.from_numpy(np.load(self.samples[idx]))
        else:
            video = self._load_frames(self.samples[idx])

        if video.ndim == 3:
            video = video.unsqueeze(1)
        if video.dtype == torch.uint8:
            video = video.float() / 255.0

        T = video.shape[0]
        if T > self.seq_len:
            start = torch.randint(0, T - self.seq_len, (1,)).item()
            video = video[start : start + self.seq_len]
        elif T < self.seq_len:
            pad = torch.zeros(self.seq_len - T, *video.shape[1:])
            video = torch.cat([video, pad], dim=0)

        if self.transform:
            video = self.transform(video)

        return video

    def _load_frames(self, frame_dir: Path) -> torch.Tensor:
        import cv2
        frames = []
        for img_path in sorted(frame_dir.glob("*.png")) + sorted(frame_dir.glob("*.jpg")):
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (self.image_size, self.image_size))
            frames.append(torch.from_numpy(img).permute(2, 0, 1))
        return torch.stack(frames)
