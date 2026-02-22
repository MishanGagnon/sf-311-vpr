"""
Main entry point for solve-sf-vpr.

Run with: python main.py
"""

import logging
from pathlib import Path

from embeddings import get_device, get_embeddings_batched
from fetch_sf311 import download_sf311_images_batch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    logger.info("Using device: %s", get_device())

    base_dir = Path(__file__).parent / "test-images"
    download_dir = base_dir / "bulk-live"
    download_dir.mkdir(parents=True, exist_ok=True)

    # Small test batch so we can quickly verify downloader behavior.
    # target_images = 100
    # downloaded, next_offset = download_sf311_images_batch(
    #     output_dir=download_dir,
    #     batch_size=target_images,
    #     start_offset=0,
    #     page_limit=200,
    #     order="newest",
    # )
    # logger.info(
    #     "Downloaded %s/%s images into %s (next_offset=%s)",
    #     downloaded,
    #     target_images,
    #     download_dir,
    #     next_offset,
    # )

    embeddings, _paths, batch_timings = get_embeddings_batched(download_dir)
    logger.info("Batched: %s embeddings from %s", embeddings.shape[0], download_dir)
    logger.info("Batched timing: %s", batch_timings)


if __name__ == "__main__":
    main()
