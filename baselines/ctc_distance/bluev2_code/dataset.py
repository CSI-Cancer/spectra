import os
import random
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
import torchvision.transforms.v2 as v2
from torch.utils.data import Dataset, Sampler

INPUT_MODE_4CH = "4ch_masked"
INPUT_MODE_5CH = "5ch_masked_plus_mask"
INPUT_MODE_UNIVERSAL = "1ch_universal_concat"
VALID_INPUT_MODES = {INPUT_MODE_4CH, INPUT_MODE_5CH, INPUT_MODE_UNIVERSAL}
VALID_CACHE_MODES = {"none", "ram_fp16", "ram_fp32"}
VALID_SAMPLE_DTYPES = {"fp16", "fp32"}


class ChannelJitter:
    def __init__(self, brightness: float, contrast: float, saturation: float):
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = x * torch.empty(1).uniform_(1 - self.brightness, 1 + self.brightness).item()
        mean = x.mean()
        x = (x - mean) * torch.empty(1).uniform_(1 - self.contrast, 1 + self.contrast).item() + mean
        saturation_factor = torch.empty(x.shape[0]).uniform_(
            1 - self.saturation, 1 + self.saturation
        ).view(x.shape[0], 1, 1)
        x = x * saturation_factor
        return x


def build_simclr_transform(crop_size: int = 75) -> v2.Compose:
    cjitter = v2.RandomApply([ChannelJitter(0.4, 0.4, 0.4)], p=0.5)
    rrotate = v2.RandomApply([v2.RandomRotation(degrees=(-180.0, 180.0))], p=0.5)
    hflip = v2.RandomHorizontalFlip(p=0.5)
    vflip = v2.RandomVerticalFlip(p=0.5)
    raffine = v2.RandomApply([v2.RandomAffine(degrees=0, translate=(0.2, 0.2))], p=0.5)
    gblur = v2.RandomApply([v2.GaussianBlur(kernel_size=3, sigma=(0.5, 2.0))], p=0.5)
    rcrop = v2.RandomApply([v2.RandomResizedCrop(size=crop_size, scale=(0.5, 0.8))], p=0.5)
    return v2.Compose([cjitter, rrotate, hflip, vflip, raffine, gblur, rcrop])


def resolve_slide_paths(
    slide_list_path: str,
    slide_folder: str,
) -> Tuple[List[str], List[str]]:
    with open(slide_list_path, "r", encoding="utf-8") as handle:
        slide_ids = [line.strip() for line in handle if line.strip()]

    slide_paths: List[str] = []
    missing_slide_ids: List[str] = []

    for slide_id in slide_ids:
        h5_path = os.path.join(slide_folder, slide_id, f"{slide_id}.hdf5")
        if os.path.exists(h5_path):
            slide_paths.append(h5_path)
        else:
            missing_slide_ids.append(slide_id)

    return slide_paths, missing_slide_ids


def split_slide_paths(
    slide_paths: Sequence[str],
    val_fraction: float,
    seed: int,
) -> Tuple[List[str], List[str]]:
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be in [0.0, 1.0).")

    shuffled = list(slide_paths)
    random.Random(seed).shuffle(shuffled)

    if not shuffled:
        return [], []

    val_count = int(len(shuffled) * val_fraction)
    if val_fraction > 0.0 and len(shuffled) > 1 and val_count == 0:
        val_count = 1

    if val_count >= len(shuffled):
        val_count = len(shuffled) - 1

    if val_count <= 0:
        return shuffled, []

    val_paths = shuffled[:val_count]
    train_paths = shuffled[val_count:]
    return train_paths, val_paths


class SimCLRH5Dataset(Dataset):
    def __init__(
        self,
        slide_paths: Sequence[str],
        input_mode: str = INPUT_MODE_5CH,
        transform: Optional[v2.Compose] = None,
        normalize_divisor: float = 65535.0,
        expected_image_channels: int = 4,
        cache_mode: str = "none",
        sample_dtype: Optional[str] = None,
    ):
        if input_mode not in VALID_INPUT_MODES:
            raise ValueError(f"input_mode must be one of {sorted(VALID_INPUT_MODES)}")
        if cache_mode not in VALID_CACHE_MODES:
            raise ValueError(f"cache_mode must be one of {sorted(VALID_CACHE_MODES)}")
        if sample_dtype is None:
            sample_dtype = "fp16" if cache_mode == "ram_fp16" else "fp32"
        sample_dtype = sample_dtype.lower()
        if sample_dtype not in VALID_SAMPLE_DTYPES:
            raise ValueError(f"sample_dtype must be one of {sorted(VALID_SAMPLE_DTYPES)}")

        self.slide_paths = list(slide_paths)
        self.input_mode = input_mode
        self.transform = transform
        self.normalize_divisor = normalize_divisor
        self.expected_image_channels = expected_image_channels
        self.cache_mode = cache_mode
        self.sample_dtype = sample_dtype

        self.samples: List[Tuple[str, int]] = []
        self.indices_by_slide: Dict[str, List[int]] = {}
        self._h5_handles: Dict[str, h5py.File] = {}
        self._image_shape: Optional[Tuple[int, ...]] = None
        self._ram_cache: Optional[List[torch.Tensor]] = None

        print(f"Indexing {len(self.slide_paths)} slides...")
        for path in self.slide_paths:
            try:
                with h5py.File(path, "r") as h5_file:
                    num_images = h5_file["images"].shape[0]
                    if self._image_shape is None:
                        self._image_shape = tuple(h5_file["images"].shape[1:])
                    start_idx = len(self.samples)
                    self.samples.extend((path, i) for i in range(num_images))
                    self.indices_by_slide[path] = list(range(start_idx, start_idx + num_images))
            except Exception as error:
                print(f"Skipping {path}: {error}")

        print(f"Total images indexed: {len(self.samples)}")
        if self.cache_mode != "none":
            self.preload_to_ram()

    def __len__(self) -> int:
        return len(self.samples)

    def _get_h5_handle(self, path: str) -> h5py.File:
        handle = self._h5_handles.get(path)
        if handle is None:
            handle = h5py.File(path, "r")
            self._h5_handles[path] = handle
        return handle

    def _prepare_masked_channels(
        self,
        image: np.ndarray,
        mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        image = image.astype("float32")
        if image.ndim == 2:
            image = image[:, :, None]

        if image.shape[-1] < self.expected_image_channels:
            raise ValueError(
                f"Expected at least {self.expected_image_channels} microscopy channels, got {image.shape[-1]}"
            )

        image = image[:, :, : self.expected_image_channels]

        mask = (mask > 0).astype("float32")
        if mask.ndim == 2:
            mask = mask[:, :, None]

        masked_channels = (image * mask) / self.normalize_divisor
        return masked_channels, mask

    def _build_model_input(self, masked_channels: np.ndarray, mask: np.ndarray) -> torch.Tensor:
        if self.input_mode == INPUT_MODE_4CH:
            combined = masked_channels
        elif self.input_mode == INPUT_MODE_5CH:
            combined = np.concatenate([masked_channels, mask], axis=-1)
        else:
            combined = masked_channels

        combined = np.moveaxis(combined, -1, 0)
        return torch.from_numpy(combined)

    def _cached_dtype(self) -> torch.dtype:
        if self.cache_mode == "ram_fp16":
            return torch.float16
        return torch.float32

    def _sample_dtype(self) -> torch.dtype:
        if self.sample_dtype == "fp16":
            return torch.float16
        return torch.float32

    def _input_channels(self) -> int:
        if self.input_mode == INPUT_MODE_5CH:
            return self.expected_image_channels + 1
        return self.expected_image_channels

    @property
    def input_channels(self) -> int:
        return self._input_channels()

    def estimate_cache_gib(self) -> Optional[float]:
        if self._image_shape is None:
            return None

        if len(self._image_shape) < 2:
            return None

        h, w = self._image_shape[0], self._image_shape[1]
        channels = self.input_channels
        bytes_per_val = 2 if self.cache_mode == "ram_fp16" else 4
        total_bytes = len(self.samples) * h * w * channels * bytes_per_val
        return float(total_bytes) / float(1024**3)

    def preload_to_ram(self) -> None:
        dtype = self._cached_dtype()
        estimated = self.estimate_cache_gib()
        if estimated is not None:
            print(
                f"Preloading dataset to RAM with cache_mode={self.cache_mode} "
                f"(estimated {estimated:.2f} GiB)."
            )
        else:
            print(f"Preloading dataset to RAM with cache_mode={self.cache_mode}.")

        cached: List[torch.Tensor] = [None] * len(self.samples)  # type: ignore

        for path, indices in self.indices_by_slide.items():
            h5_file = self._get_h5_handle(path)
            for global_idx in indices:
                _, local_idx = self.samples[global_idx]
                image = h5_file["images"][local_idx]
                mask = h5_file["masks"][local_idx]
                masked_channels, mask = self._prepare_masked_channels(image, mask)
                x = self._build_model_input(masked_channels, mask).to(dtype=dtype)
                cached[global_idx] = x

        self._ram_cache = cached
        self.close()
        print("RAM preload complete.")

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._ram_cache is not None:
            x = self._ram_cache[idx].clone()
        else:
            path, local_idx = self.samples[idx]
            h5_file = self._get_h5_handle(path)

            image = h5_file["images"][local_idx]
            mask = h5_file["masks"][local_idx]

            masked_channels, mask = self._prepare_masked_channels(image, mask)
            x = self._build_model_input(masked_channels, mask)

        x = x.to(dtype=self._sample_dtype())

        if self.transform is None:
            return x.clone(), x.clone()

        xi = self.transform(x)
        xj = self.transform(x)
        return xi, xj

    def close(self) -> None:
        for handle in self._h5_handles.values():
            try:
                handle.close()
            except Exception:
                pass
        self._h5_handles.clear()

    def __del__(self) -> None:
        self.close()


class SlideBatchSampler(Sampler[List[int]]):
    """Batches indices from a single slide to improve HDF5 read locality."""

    def __init__(
        self,
        dataset: SimCLRH5Dataset,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 42,
    ):
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")

        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self._epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self._epoch)
        slide_batches: List[List[int]] = []

        for indices in self.dataset.indices_by_slide.values():
            local = list(indices)
            if self.shuffle:
                rng.shuffle(local)

            for i in range(0, len(local), self.batch_size):
                batch = local[i : i + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                slide_batches.append(batch)

        if self.shuffle:
            rng.shuffle(slide_batches)

        self._epoch += 1
        for batch in slide_batches:
            yield batch

    def __len__(self) -> int:
        total = 0
        for indices in self.dataset.indices_by_slide.values():
            if self.drop_last:
                total += len(indices) // self.batch_size
            else:
                total += (len(indices) + self.batch_size - 1) // self.batch_size
        return total
