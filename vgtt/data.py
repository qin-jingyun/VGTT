"""CO3Dv2 training sequences with VGGT camera and scene-scale conventions."""

# CO3D calibration and preprocessing follow VGGT, Copyright (c) Meta Platforms, Inc. and affiliates.
# See third_party/VGGT-LICENSE.txt.

import gzip
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision import transforms


# The training split used by the VGGT CO3D loader.
_SEEN = frozenset("""
apple backpack banana baseballbat baseballglove bench bicycle bottle bowl broccoli cake
car carrot cellphone chair cup donut hairdryer handbag hydrant keyboard laptop microwave
motorcycle mouse orange parkingmeter pizza plant stopsign teddybear toaster toilet toybus
toyplane toytrain toytruck tv umbrella vase wineglass
""".split())


@dataclass
class _Sequence:
    name: str
    paths: tuple[str, ...]
    extrinsics: np.ndarray
    intrinsics: np.ndarray


class _EmptyGeometry(ValueError):
    """The sampled views contain no valid depth after cropping."""


def _read_frame(path):
    scene = path.parent.parent
    with Image.open(path) as image_file:
        image = image_file.convert("RGB")
    depth_path = scene / "depths" / (path.name + ".geometric.png")
    with Image.open(depth_path) as depth_file:
        depth = np.asarray(depth_file, dtype=np.uint16).view(np.float16).astype(np.float32)
    mask_path = scene / "depth_masks" / (path.stem + ".png")
    with Image.open(mask_path) as mask_file:
        mask = np.asarray(mask_file.convert("L")) > 128
    if depth.shape != mask.shape or depth.shape != image.size[::-1]:
        raise ValueError(f"Unaligned RGB, depth, or validity mask for {path}")
    depth[~mask | ~np.isfinite(depth) | (depth <= 0)] = 0
    limit = np.percentile(depth, 98)
    if limit > 0:
        depth[depth > limit] = 0
    return image, depth


def _prepare_frame(path, intrinsic, size, rng):
    image, depth = _read_frame(path)
    width, height = image.size
    intrinsic = intrinsic.copy()
    center = intrinsic[:2, 2].copy()
    shape = np.array([width, height])
    # Center the first crop on the principal point, with VGGT's random scale jitter.
    crop_extent = shape * np.minimum(rng.uniform(0.8, 1.2, 2), 1)
    radius = np.floor(np.minimum(np.minimum(center, shape - center), crop_extent / 2)).astype(int)
    if np.any(radius < 1):
        raise ValueError(f"Principal point outside the usable image area for {path}")
    left, top = np.floor(center).astype(int) - radius
    right, bottom = np.floor(center).astype(int) + radius
    image = image.crop((left, top, right, bottom))
    depth = depth[top:bottom, left:right]
    intrinsic[:2, 2] -= [left, top]

    margin = 4 + size * rng.triangular(0, 0, 0.3)
    factor = (size + margin) / min(image.size)
    source_wh = np.array(image.size)
    target_wh = np.floor(factor * source_wh).astype(int)
    mode = Image.Resampling.LANCZOS if factor < 1 else Image.Resampling.BICUBIC
    image = image.resize(tuple(target_wh), mode)
    # Nearest-neighbor sampling preserves invalid depth and depth discontinuities.
    xs = np.arange(target_wh[0]) * source_wh[0] // target_wh[0]
    ys = np.arange(target_wh[1]) * source_wh[1] // target_wh[1]
    depth = depth[np.ix_(ys, xs)]
    scale = target_wh / source_wh
    intrinsic[:2, 2] += 0.5
    intrinsic[:2, :] *= scale[:, None]
    intrinsic[:2, 2] -= 0.5

    left, top = np.clip(np.floor(intrinsic[:2, 2]).astype(int) - size // 2, 0, target_wh - size)
    image = image.crop((left, top, left + size, top + size))
    depth = depth[top:top + size, left:left + size]
    intrinsic[:2, 2] -= [left, top]
    return np.asarray(image), depth, intrinsic


def _normalize_scene(depths, intrinsics, extrinsics):
    """Return first-camera point maps, relative cameras, and depths at one common scale."""
    rotations, translations = extrinsics[:, :, :3], extrinsics[:, :, 3]
    relative_rotations = rotations @ rotations[0].T
    relative_translations = translations - (relative_rotations @ translations[0])
    height, width = depths.shape[1:]
    u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    pixels = np.stack([u, v, np.ones_like(u)], axis=-1).reshape(-1, 3)
    points = np.empty((*depths.shape, 3), dtype=np.float32)
    masks = depths > 1e-8
    for idx, (intrinsic, rotation, translation) in enumerate(
        zip(intrinsics, relative_rotations, relative_translations)
    ):
        rays = (pixels @ np.linalg.inv(intrinsic).T).reshape(height, width, 3)
        in_camera = rays * depths[idx, ..., None]
        points[idx] = (in_camera - translation) @ rotation
    count = masks.sum()
    if not count:
        raise _EmptyGeometry("Sampled views have no valid depth pixels for scene-scale normalization")
    distances = np.linalg.norm(points, axis=-1)
    scale = float(np.clip(np.sum(distances, where=masks, dtype=np.float64) / (count + 1e-3), 1e-6, 1e6))
    points /= scale
    points[~masks] = 0
    cameras = np.concatenate((relative_rotations, relative_translations[:, :, None] / scale), axis=2)
    return depths / scale, cameras, points, masks


class CO3DDataset(Dataset):
    """Read the VGGT per-category train annotations and CO3Dv2 RGB-D files.

    Index with (sequence index, number of views, sample seed). Each sample uses
    a single calibration-aware crop per frame and one scale for the whole scene.
    """

    def __init__(self, data_root, annotation_root, *, image_size=518, min_sequence_length=24):
        self.root = Path(data_root)
        annotations = Path(annotation_root)
        if not self.root.is_dir() or not annotations.is_dir():
            raise FileNotFoundError(f"Check CO3D data root {self.root} and annotation root {annotations}")
        if image_size <= 0 or image_size % 14 != 0:
            raise ValueError("image_size must be a positive multiple of the VGGT patch size (14)")
        if min_sequence_length < 1:
            raise ValueError("min_sequence_length must be positive")
        self.image_size = image_size
        self.sequences = []
        for file in sorted(annotations.glob("*_train.jgz")):
            category = file.name.removesuffix("_train.jgz")
            if category not in _SEEN or not (self.root / category).is_dir():
                continue
            with gzip.open(file, "rt", encoding="utf-8") as stream:
                scenes = json.load(stream)
            for name, frames in scenes.items():
                if len(frames) < min_sequence_length:
                    continue
                paths = tuple(frame["filepath"] for frame in frames)
                if not (self.root / paths[0]).parent.is_dir():
                    continue
                extrinsics = np.asarray([frame["extri"] for frame in frames], dtype=np.float32)
                intrinsics = np.asarray([frame["intri"] for frame in frames], dtype=np.float32)
                if extrinsics.shape != (len(paths), 3, 4) or intrinsics.shape != (len(paths), 3, 3):
                    raise ValueError(f"Invalid calibration dimensions in {file.name}, sequence {name}")
                if not np.isfinite(extrinsics).all() or not np.isfinite(intrinsics).all():
                    raise ValueError(f"Non-finite calibration in {file.name}, sequence {name}")
                self.sequences.append(_Sequence(name, paths, extrinsics, intrinsics))
            del scenes
        if not self.sequences:
            raise ValueError(
                "No matching CO3D training sequences. Check the category directories, "
                "*_train.jgz annotation files, and minimum sequence length."
            )
        self.color_transform = transforms.Compose([
            transforms.RandomApply([transforms.ColorJitter(0.5, 0.5, 0.5, 0.1)], p=0.9),
            transforms.RandomGrayscale(p=0.05),
        ])

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        sequence_index, num_views, seed = index
        rng = np.random.default_rng(seed)
        if not 0 <= sequence_index < len(self) or num_views < 1:
            raise IndexError("Invalid CO3D sequence index or view count")
        attempted = []
        for attempt in range(8):
            # First retry another set of views from this scene, then try other scenes.
            if attempt >= 2 and len(self) > 1:
                sequence_index = (sequence_index + int(rng.integers(1, len(self)))) % len(self)
            scene = self.sequences[sequence_index]
            ids = rng.choice(len(scene.paths), size=num_views, replace=True)
            try:
                return self._load_views(scene, ids, rng, seed)
            except _EmptyGeometry:
                attempted.append(f"{scene.name}{ids.tolist()}")
        raise _EmptyGeometry("No valid CO3D depth after eight samples: " + ", ".join(attempted))

    def _load_views(self, scene, ids, rng, seed):
        frames = [
            _prepare_frame(self.root / scene.paths[i], scene.intrinsics[i], self.image_size, rng)
            for i in ids
        ]
        images, depths, intrinsics = (np.stack(items) for items in zip(*frames))
        depths, extrinsics, points, masks = _normalize_scene(depths, intrinsics, scene.extrinsics[ids])
        images = torch.from_numpy(images).permute(0, 3, 1, 2).float().div_(255)
        # Give each sample its own augmentation RNG, independent of worker count.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            if rng.random() > 0.3:
                images = self.color_transform(images)
            else:
                images = torch.stack([self.color_transform(frame) for frame in images])
        return {
            "images": images,
            "depths": torch.from_numpy(depths),
            "intrinsics": torch.from_numpy(intrinsics),
            "extrinsics": torch.from_numpy(extrinsics),
            "world_points": torch.from_numpy(points),
            "point_masks": torch.from_numpy(masks),
        }


class CO3DBatchSampler(Sampler):
    """Shuffle sequences per epoch, sharing the sampled view count across each global batch."""

    def __init__(self, dataset, *, batch_size=1, min_views=4, max_views=16, seed=0, rank=0, world_size=1):
        if not 1 <= min_views <= max_views:
            raise ValueError("Expected 1 <= min_views <= max_views")
        if batch_size < 1 or not 0 <= rank < world_size or seed < 0:
            raise ValueError("Invalid batch size, rank, world size, or seed")
        self.num_scenes = len(dataset)
        self.batch_size = batch_size
        self.min_views = min_views
        self.max_views = max_views
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return math.ceil(self.num_scenes / (self.batch_size * self.world_size))

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        global_batch = self.batch_size * self.world_size
        # Pad the shuffled tail so every rank executes the same number of updates.
        order = np.resize(rng.permutation(self.num_scenes), len(self) * global_batch)
        for offset in range(0, len(order), global_batch):
            count = int(rng.integers(self.min_views, self.max_views + 1))
            seeds = rng.integers(2**63 - 1, size=global_batch)
            start = self.rank * self.batch_size
            yield [(int(order[offset + i]), count, int(seeds[i])) for i in range(start, start + self.batch_size)]
