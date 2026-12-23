# Copyright 2026 Albert Nieto
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""EuroSAT RGB from its original folder layout (one folder per class).

Needs the ``datasets`` extra (for Pillow, installed with torchvision).
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

EUROSAT_URL = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1"
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _download(root: Path) -> None:
    logger.info("Downloading EuroSAT RGB to %s", root)
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        archive = Path(tmp) / "eurosat.zip"
        with urllib.request.urlopen(EUROSAT_URL) as response, open(archive, "wb") as f:
            shutil.copyfileobj(response, f)
        with zipfile.ZipFile(archive) as z:
            z.extractall(tmp)
        (Path(tmp) / "EuroSAT_RGB").rename(root)


def load_eurosat_rgb(
    root="data/EuroSAT_RGB",
    n_per_class: int | None = 50,
    image_size: int = 16,
    classes: list[str] | None = None,
    random_state: int = 42,
    download: bool = False,
    normalize: bool = True,
):
    """Images of EuroSAT RGB, resized and normalised as in arXiv:2506.20355.

    Args:
        root: Folder that holds one folder of images per class.
        n_per_class: Images drawn from every class (``None``: all).
        image_size: Height and width after resizing.
        classes: Class folder names to keep (``None``: all, sorted by name).
        random_state: Seed of the draw.
        download: Fetch the dataset from Zenodo if ``root`` does not exist.
        normalize: Subtract the ImageNet mean and divide by its deviation.

    Returns:
        ``X`` of shape ``(n, 3 * image_size**2)`` (channel by channel), integer
        ``y`` and the list of class names, ``y`` indexing into it.

    Raises:
        FileNotFoundError: If ``root`` or a class folder is missing.
    """
    from PIL import Image

    root = Path(root)
    if not root.is_dir():
        if not download:
            raise FileNotFoundError(f"{root} not found; pass download=True.")
        _download(root)
    names = sorted(classes or (p.name for p in root.iterdir() if p.is_dir()))
    rng = np.random.default_rng(random_state)
    images, labels = [], []
    for label, name in enumerate(names):
        files = sorted((root / name).glob("*.*"))
        if not files:
            raise FileNotFoundError(f"No images in {root / name}.")
        if n_per_class is not None and n_per_class < len(files):
            chosen = rng.choice(len(files), size=n_per_class, replace=False)
            files = [files[i] for i in sorted(chosen)]
        for path in files:
            with Image.open(path) as image:
                image = image.convert("RGB").resize(
                    (image_size, image_size), Image.BILINEAR
                )
                pixels = np.asarray(image, dtype=np.float32) / 255.0
            if normalize:
                pixels = (pixels - _MEAN) / _STD
            images.append(pixels.transpose(2, 0, 1).reshape(-1))
            labels.append(label)
    return np.stack(images), np.array(labels), names
