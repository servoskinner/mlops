import random
from collections.abc import Callable
from enum import Enum
from pathlib import Path

from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.datasets.utils import download_and_extract_archive
from torchvision.transforms import ToTensor

URL = "https://archive.ics.uci.edu/static/public/773/defungi.zip"

class Split(Enum):
    TRAIN = 0
    VAL = 1
    TEST = 2


class DeFungi(ImageFolder):
    # Детерминированный способ разделить на train/val/test по ID изображений
    def should_include(self, id : int) -> bool:

        seeded = random.Random(self._seed)
        seeded = random.Random(seeded.randint(0, 2**32-1) + id)
        mod = seeded.randint(0, self._id_modulo-1)

        if mod < self._train_offset:
            return self._split == Split.TRAIN
        elif mod < self._val_offset:
            return self._split == Split.VAL
        else:
            return self._split == Split.TEST

    def __init__(
        self, 
        root: Path, 
        split : Split = Split.TRAIN,
        train_parts : int = 1,
        val_parts : int = 0,
        test_parts : int = 0,
        split_seed : int = 0,
        transform: Callable | None = None,
        ) -> None:

        self._id_modulo = train_parts + val_parts + test_parts
        self._train_offset = train_parts
        self._val_offset = train_parts + val_parts
        self._split = split
        self._seed = split_seed

        data = root / "defungi"
        if not data.exists():
            download_and_extract_archive(URL, str(root), str(data))
        super().__init__(data, transform=transform)
        self.samples = [
            s for i, s in enumerate(self.samples)
            if self.should_include(i)
        ]
        self.targets = [label for _, label in self.samples]

SEED = 1111

shares = {Split.TRAIN: 4, Split.VAL: 1, Split.TEST: 1}

DATASET = {}
for s in shares:
    DATASET[s] = DeFungi(
        Path("data"), 
        s, 
        shares[Split.TRAIN],
        shares[Split.VAL],
        shares[Split.TEST],
        SEED,
        ToTensor())

LOADER = {
    Split.TRAIN: DataLoader(DATASET[Split.TRAIN], batch_size=32, shuffle=True),
    Split.VAL: DataLoader(DATASET[Split.TRAIN], batch_size=128, shuffle=True),
    Split.TEST: DataLoader(DATASET[Split.TRAIN], batch_size=128, shuffle=True),
}