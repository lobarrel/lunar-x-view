"""Image transforms with mild illumination augmentations."""

from __future__ import annotations

import random

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image


def load_gray(path) -> Image.Image:
    return Image.open(path).convert("L")


def to_tensor_rgb(img: Image.Image, grayscale_to_rgb: bool = True) -> torch.Tensor:
    if grayscale_to_rgb and img.mode == "L":
        img = img.convert("RGB")
    t = TF.to_tensor(img)  # [C,H,W] in [0,1]
    if grayscale_to_rgb:
        mean = (0.5, 0.5, 0.5)
        std = (0.5, 0.5, 0.5)
    else:
        mean = (0.5,)
        std = (0.5,)
    return TF.normalize(t, mean=mean, std=std)


class IlluminationAugment:
    """Cheap lighting jitter to mimic sun-angle mismatch vs the fixed map."""

    def __init__(
        self,
        p: float = 0.8,
        gamma_range: tuple[float, float] = (0.6, 1.6),
        contrast_range: tuple[float, float] = (0.7, 1.3),
        brightness_range: tuple[float, float] = (0.7, 1.3),
    ):
        self.p = p
        self.gamma_range = gamma_range
        self.contrast_range = contrast_range
        self.brightness_range = brightness_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        arr = np.asarray(img).astype(np.float32) / 255.0
        gamma = random.uniform(*self.gamma_range)
        arr = np.clip(arr**gamma, 0.0, 1.0)
        # Horizontal gradient = fake sun azimuth shift
        if random.random() < 0.5 and arr.ndim == 2:
            h, w = arr.shape
            ramp = np.linspace(
                random.uniform(0.7, 1.0),
                random.uniform(0.7, 1.0),
                w,
                dtype=np.float32,
            )
            if random.random() < 0.5:
                ramp = ramp[::-1].copy()
            arr = np.clip(arr * ramp[None, :], 0.0, 1.0)
        contrast = random.uniform(*self.contrast_range)
        brightness = random.uniform(*self.brightness_range)
        mean = arr.mean()
        arr = np.clip((arr - mean) * contrast + mean * brightness, 0.0, 1.0)
        out = (arr * 255.0).astype(np.uint8)
        return Image.fromarray(out, mode=img.mode)


class PanoTransform:
    def __init__(
        self,
        size: tuple[int, int],
        train: bool = False,
        grayscale_to_rgb: bool = True,
    ):
        self.size = size  # (H, W)
        self.train = train
        self.grayscale_to_rgb = grayscale_to_rgb
        self.aug = IlluminationAugment() if train else None

    def __call__(self, img: Image.Image) -> torch.Tensor:
        img = img.resize((self.size[1], self.size[0]), Image.BILINEAR)
        if self.aug is not None:
            img = self.aug(img)
        return to_tensor_rgb(img, self.grayscale_to_rgb)


class TileTransform:
    def __init__(
        self,
        size: tuple[int, int],
        train: bool = False,
        grayscale_to_rgb: bool = True,
    ):
        self.size = size
        self.train = train
        self.grayscale_to_rgb = grayscale_to_rgb
        self.aug = IlluminationAugment(p=0.5) if train else None

    def __call__(self, img: Image.Image) -> torch.Tensor:
        img = img.resize((self.size[1], self.size[0]), Image.BILINEAR)
        if self.aug is not None:
            img = self.aug(img)
        return to_tensor_rgb(img, self.grayscale_to_rgb)
