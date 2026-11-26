"""Exact, bounded RAM storage for an existing frozen-feature HDF5 cache.

Only full-byte-equal image rows share storage. Question order, numeric variants,
text rows and targets are preserved. Load before Linux fork DataLoader workers;
the NumPy backing arrays are immutable and worker tensors receive private copies.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import h5py
import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # The storage/provenance checks also run without CUDA/Torch.
    torch = None
    Dataset = object

FIELDS = ("image_features", "text_features", "attention_mask", "answer_target")
DTYPES = (np.dtype("float16"), np.dtype("float16"), np.dtype("int8"), np.dtype("float32"))


def sha256_file(path, progress=None, chunk_bytes=32 * 1024 * 1024):
    total, digest = 0, hashlib.sha256()
    size = Path(path).stat().st_size
    with Path(path).open("rb") as stream:
        while data := stream.read(chunk_bytes):
            digest.update(data)
            total += len(data)
            if progress:
                progress(phase="feature_cache_content_hashing", bytes_hashed=total, bytes_total=size)
    return digest.hexdigest()


def image_digest(row):
    return hashlib.sha256(memoryview(row).cast("B")).digest()


class SampleIds:
    """Small read-only metadata view used by the canonical evaluate function."""
    def __init__(self, question_ids, image_ids):
        self.question_ids = np.array(question_ids, dtype=np.int64, copy=True)
        self.image_ids = np.array(image_ids, dtype=np.int64, copy=True)
        if self.question_ids.ndim != 1 or self.question_ids.shape != self.image_ids.shape:
            raise ValueError("Validation question/image IDs must be aligned vectors")
        self.question_ids.flags.writeable = self.image_ids.flags.writeable = False

    def __len__(self):
        return len(self.question_ids)

    def __getitem__(self, index):
        return {"question_id": int(self.question_ids[index]), "image_id": int(self.image_ids[index])}


class MemoryFeatureDataset(Dataset):
    def __init__(self, image_pool, image_indices, text, masks, targets, samples=()):
        self.image_pool, self.image_indices = image_pool, image_indices
        self.text, self.masks, self.targets = text, masks, targets
        self.samples = samples

    def __len__(self):
        return len(self.image_indices)

    def numpy_row(self, index):
        return (self.image_pool[self.image_indices[index]], self.text[index],
                self.masks[index].astype("int64"), self.targets[index])

    def __getitem__(self, index):
        if torch is None:
            raise RuntimeError("Torch is required to construct training batches")
        # Original HDF5 __getitem__ returns fresh writable row buffers. Private
        # copies retain that contract and prevent Torch bypassing NumPy read-only.
        image, text, mask, target = self.numpy_row(index)
        return tuple(torch.from_numpy(row.copy()) for row in (image, text, mask, target))


def load_memory_features(path, *, max_unique_images=130_000, chunk_rows=512,
                         max_array_bytes=42_000_000_000, expected_shapes=None,
                         validation_samples=(), progress=None, digest_row=image_digest):
    """Load in sequential chunks; never allocate a dense repeated-image array.

    ``max_unique_images`` is a hard capacity, not an equality assumption. A
    digest hit always requires byte comparison, including SHA collisions, signed
    zeros, and different NaN payloads. No disk/RAM fallback changes row values.
    """
    if max_unique_images < 1 or chunk_rows < 1:
        raise ValueError("Image capacity and chunk_rows must be positive")
    with h5py.File(path, "r") as cache:
        shapes = {}
        for split in ("train", "val"):
            group = cache[split]
            shapes[split] = {name: tuple(group[name].shape) for name in FIELDS}
            n = shapes[split][FIELDS[0]][0]
            for name, dtype in zip(FIELDS, DTYPES):
                if group[name].dtype != dtype or group[name].shape[0] != n:
                    raise ValueError(f"Unexpected row dtype/count: {split}/{name}")
            if expected_shapes and shapes[split] != expected_shapes[split]:
                raise ValueError(f"Unexpected frozen feature dimensions: {split}")
        image_shape = shapes["train"]["image_features"][1:]
        if shapes["val"]["image_features"][1:] != image_shape:
            raise ValueError("Train/validation image dimensions differ")
        allocated = max_unique_images * int(np.prod(image_shape)) * 2
        allocated += sum(shape[0] * np.dtype("int32").itemsize
                         for shape in (s["image_features"] for s in shapes.values()))
        allocated += sum(int(np.prod(shapes[split][name])) * dtype.itemsize
                         for split in shapes for name, dtype in zip(FIELDS[1:], DTYPES[1:]))
        if allocated > max_array_bytes:
            raise MemoryError(f"RAM array capacity {allocated} exceeds limit {max_array_bytes}")
        if len(validation_samples) != shapes["val"]["image_features"][0]:
            raise ValueError("Validation metadata row count differs from cache")
        image_pool = np.empty((max_unique_images, *image_shape), dtype=np.float16)
        buffers, unique, buckets = {}, 0, {}
        train_sum = np.zeros(shapes["train"]["answer_target"][1], dtype=np.float64)
        for split in ("train", "val"):
            group, shape = cache[split], shapes[split]
            n = shape["image_features"][0]
            indices = np.empty(n, dtype=np.int32)
            text, masks, targets = (np.empty(shape[name], dtype=dtype)
                                    for name, dtype in zip(FIELDS[1:], DTYPES[1:]))
            buffers[split] = (indices, text, masks, targets)
            for start in range(0, n, chunk_rows):
                stop = min(start + chunk_rows, n)
                images = group["image_features"][start:stop]
                for offset, row in enumerate(images):
                    key = digest_row(row)
                    candidates = buckets.get(key, ())
                    match = next((index for index in candidates
                                  if np.array_equal(image_pool[index].view(np.uint8), row.view(np.uint8))), None)
                    if match is None:
                        if unique == max_unique_images:
                            raise MemoryError(f"Exact image variants exceed capacity {max_unique_images}")
                        match = unique
                        image_pool[unique] = row
                        buckets.setdefault(key, []).append(unique)
                        unique += 1
                    indices[start + offset] = match
                for name, destination in zip(FIELDS[1:], (text, masks, targets)):
                    group[name].read_direct(destination, np.s_[start:stop], np.s_[start:stop])
                if split == "train":
                    # Binary FP32 targets sum exactly in FP64 at VQA row counts.
                    train_sum += targets[start:stop].sum(axis=0, dtype=np.float64)
                if progress:
                    progress(phase="memory_cache_loading", split=split, feature_samples=stop,
                             feature_total=n, unique_image_rows=unique)
        del buckets
    # Slicing keeps the original capacity allocation alive; disclose both sizes.
    image_pool.flags.writeable = False
    pool_view = image_pool[:unique]
    datasets = {}
    for split, arrays in buffers.items():
        for array in arrays:
            array.flags.writeable = False
        datasets[split] = MemoryFeatureDataset(pool_view, *arrays,
                            samples=validation_samples if split == "val" else ())
    stored = allocated - (max_unique_images - unique) * int(np.prod(image_shape)) * 2
    priors = (train_sum / len(datasets["train"])).astype(np.float32)
    np.clip(priors, np.float32(1e-6), np.float32(1 - 1e-6), out=priors)
    report = {"io_backend": "exact_image_dedup_readonly_ram_v1", "chunk_rows": chunk_rows,
              "unique_image_rows": unique, "image_row_capacity": max_unique_images,
              "stored_array_bytes": stored, "allocated_array_capacity_bytes": allocated,
              "shapes": shapes, "image_equality": "sha256_then_full_byte_equality",
              "array_writes": "read_only_after_load", "worker_memory": "Linux fork copy-on-write",
              "batch_tensors": "private row copies; original float16/float16/int64/float32"}
    return datasets, priors, report
