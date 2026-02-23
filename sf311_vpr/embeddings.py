"""Embedding generation for visual place recognition using MegaLoc."""

from __future__ import annotations

import logging
import time
from io import BytesIO
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

logger = logging.getLogger(__name__)

# MegaLoc expects 518x518 input
IMAGE_SIZE = 518
DEFAULT_EMBEDDING_MODEL = "gmberton/MegaLoc:get_trained_model"


@dataclass
class EmbeddingTimings:
    image_load_s: float
    tensor_prep_s: float
    forward_s: float
    total_s: float

    def __str__(self) -> str:
        return (
            f"image_load={self.image_load_s:.3f}s | "
            f"tensor_prep={self.tensor_prep_s:.3f}s | "
            f"forward={self.forward_s:.3f}s | "
            f"total={self.total_s:.3f}s"
        )


@dataclass
class BatchedEmbeddingTimings:
    image_load_s: float
    tensor_prep_s: float
    forward_s: float
    total_s: float
    n_images: int
    n_batches: int
    batch_size: int

    def __str__(self) -> str:
        per_image = self.total_s / self.n_images if self.n_images else 0
        return (
            f"n_images={self.n_images} | n_batches={self.n_batches} | batch_size={self.batch_size} | "
            f"image_load={self.image_load_s:.3f}s | tensor_prep={self.tensor_prep_s:.3f}s | "
            f"forward={self.forward_s:.3f}s | total={self.total_s:.3f}s | "
            f"{per_image:.4f}s per image"
        )


def get_device() -> torch.device:
    """Pick best available device (MPS on Mac, CUDA on NVIDIA, else CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    return torch.device("cpu")


_model = None


def _get_model():
    global _model
    if _model is None:
        _model = torch.hub.load("gmberton/MegaLoc", "get_trained_model").eval()
        _model = _model.to(get_device())
    return _model


def _pil_to_model_tensor(img: Image.Image) -> torch.Tensor:
    x = pil_to_tensor(img).float() / 255.0
    return F.interpolate(
        x.unsqueeze(0),
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)


def _compute_embeddings_from_tensors(
    tensors: list[torch.Tensor],
    batch_size: int,
    log_timings: bool,
    source_label: str,
) -> tuple[np.ndarray, BatchedEmbeddingTimings]:
    model = _get_model()
    device = next(model.parameters()).device

    t0 = time.perf_counter()
    all_embeddings = []
    tensor_prep_total = 0.0
    forward_total = 0.0

    for start in range(0, len(tensors), batch_size):
        batch_tensors = tensors[start : start + batch_size]

        tp = time.perf_counter()
        x = torch.stack(batch_tensors).to(device)
        tensor_prep_total += time.perf_counter() - tp

        tf = time.perf_counter()
        with torch.no_grad():
            emb = model(x)
        forward_total += time.perf_counter() - tf

        all_embeddings.append(emb.cpu().numpy().astype(np.float32, copy=False))

    t1 = time.perf_counter()

    embeddings = np.vstack(all_embeddings)
    n_batches = (len(tensors) + batch_size - 1) // batch_size
    timings = BatchedEmbeddingTimings(
        image_load_s=0.0,
        tensor_prep_s=tensor_prep_total,
        forward_s=forward_total,
        total_s=t1 - t0,
        n_images=len(tensors),
        n_batches=n_batches,
        batch_size=batch_size,
    )
    if log_timings:
        logger.info("embedding_batch(%s): %s", source_label, timings)

    return embeddings, timings


def get_embedding(
    image_path: str | Path,
    log_timings: bool = True,
) -> tuple[np.ndarray, EmbeddingTimings]:
    """Compute embedding for a single image."""
    model = _get_model()
    device = next(model.parameters()).device

    t0 = time.perf_counter()
    with Image.open(image_path) as img_in:
        img = img_in.convert("RGB")
    t1 = time.perf_counter()

    x = _pil_to_model_tensor(img).unsqueeze(0).to(device)
    t2 = time.perf_counter()

    with torch.no_grad():
        emb = model(x)
    t3 = time.perf_counter()

    timings = EmbeddingTimings(
        image_load_s=t1 - t0,
        tensor_prep_s=t2 - t1,
        forward_s=t3 - t2,
        total_s=t3 - t0,
    )
    if log_timings:
        logger.info("get_embedding(%s): %s", image_path, timings)

    return emb.cpu().numpy().astype(np.float32, copy=False), timings


def get_embeddings_from_bytes_batched(
    images: list[bytes],
    batch_size: int = 24,
    log_timings: bool = True,
) -> np.ndarray:
    """Compute embeddings in-memory from raw image bytes.

    Args:
        images: Raw image bytes in the same order desired for output embeddings.
        batch_size: Inference batch size.
        log_timings: Whether to log timing metadata.

    Returns:
        Embedding array of shape (n_images, embedding_dim), dtype float32.
    """
    if not images:
        raise ValueError("images cannot be empty")

    t0 = time.perf_counter()
    tensors: list[torch.Tensor] = []
    for image_bytes in images:
        with Image.open(BytesIO(image_bytes)) as img_in:
            img = img_in.convert("RGB")
        tensors.append(_pil_to_model_tensor(img))
    t1 = time.perf_counter()

    embeddings, timings = _compute_embeddings_from_tensors(
        tensors=tensors,
        batch_size=batch_size,
        log_timings=False,
        source_label="bytes",
    )
    t2 = time.perf_counter()

    timings.image_load_s = t1 - t0
    timings.total_s = t2 - t0
    if log_timings:
        logger.info("get_embeddings_from_bytes_batched: %s", timings)

    return embeddings


def get_embeddings_batched(
    directory: str | Path,
    batch_size: int = 16,
    extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp"),
    log_timings: bool = True,
) -> tuple[np.ndarray, list[Path], BatchedEmbeddingTimings]:
    """Load images from a directory and compute embeddings in batches.

    Returns:
        embeddings: Shape (n_images, embedding_dim)
        paths: List of paths in same order as embeddings
        timings: BatchedEmbeddingTimings
    """
    dir_path = Path(directory)
    paths = sorted(p for p in dir_path.iterdir() if p.is_file() and p.suffix.lower() in extensions)
    if not paths:
        raise FileNotFoundError(f"No images found in {dir_path}")

    t0 = time.perf_counter()
    tensors: list[torch.Tensor] = []
    for path in paths:
        with Image.open(path) as img_in:
            img = img_in.convert("RGB")
        tensors.append(_pil_to_model_tensor(img))
    t1 = time.perf_counter()

    embeddings, timings = _compute_embeddings_from_tensors(
        tensors=tensors,
        batch_size=batch_size,
        log_timings=False,
        source_label=str(dir_path),
    )
    t2 = time.perf_counter()

    timings.image_load_s = t1 - t0
    timings.total_s = t2 - t0
    if log_timings:
        logger.info("get_embeddings_batched(%s): %s", dir_path, timings)

    return embeddings, paths, timings
