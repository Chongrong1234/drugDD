"""High-resilience multi-connection HTTP Range downloader for Zenodo MTD2025 files."""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import time
import urllib.request
from pathlib import Path
from typing import Dict, Tuple

from lamdiff.utils.logging import get_logger
from lamdiff.utils.paths import get_data_root

logger = get_logger(__name__)

ZENODO_MTD2025_FILES: Dict[str, str] = {
    "Readme.txt": "https://zenodo.org/api/records/17197079/files/Readme.txt/content",
    "Dual_targets.csv": "https://zenodo.org/api/records/17197079/files/Dual_targets.csv/content",
    "Triple_targets.csv": "https://zenodo.org/api/records/17197079/files/Triple_targets.csv/content",
    "LiTEN_OPT.tar.gz": "https://zenodo.org/api/records/17197079/files/LiTEN_OPT.tar.gz/content",
}


def get_remote_size(url: str) -> int:
    """Query total remote archive byte size using a 1-byte HTTP Range request."""
    for attempt in range(5):
        try:
            req = urllib.request.Request(
                url,
                headers={"Range": "bytes=0-0", "User-Agent": "Mozilla/5.0 LaMDiff-Fetcher/1.0"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                cr = resp.headers.get("Content-Range", "")
                if "/" in cr:
                    return int(cr.split("/")[-1].strip())
                cl = resp.headers.get("Content-Length")
                if cl is not None:
                    return int(cl)
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2.0)
    raise RuntimeError(f"Unable to determine file size for {url}")


def _fetch_chunk(args: Tuple[str, str, int, int, int]) -> int:
    url, tmp_path, start, end, max_retries = args
    expected = end - start + 1
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "User-Agent": "Mozilla/5.0 LaMDiff-Fetcher/1.0",
                },
            )
            buf = bytearray()
            with urllib.request.urlopen(req, timeout=45) as resp:
                while len(buf) < expected:
                    piece = resp.read(min(32768, expected - len(buf)))
                    if not piece:
                        break
                    buf.extend(piece)
            if len(buf) != expected:
                raise OSError(f"Chunk {start}-{end} short read {len(buf)} != {expected}")
            fd = os.open(tmp_path, os.O_WRONLY)
            try:
                os.pwrite(fd, bytes(buf), start)
            finally:
                os.close(fd)
            return expected
        except Exception:
            if attempt + 1 == max_retries:
                raise
            time.sleep(1.5 * (attempt + 1))
    return 0


def parallel_download_file(
    url: str,
    dest_path: Path,
    num_workers: int = 24,
    chunk_kb: int = 256,
) -> Path:
    """Download a remote file using concurrent HTTP Range byte chunks."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    total_bytes = get_remote_size(url)
    if dest_path.exists() and dest_path.stat().st_size == total_bytes:
        logger.info("[SKIP] %s already complete (%.2f MB)", dest_path.name, total_bytes / 1e6)
        return dest_path

    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    with open(tmp_path, "wb") as handle:
        handle.truncate(total_bytes)

    chunk_size = chunk_kb * 1024
    chunks = []
    pos = 0
    while pos < total_bytes:
        end = min(pos + chunk_size - 1, total_bytes - 1)
        chunks.append((url, str(tmp_path), pos, end, 8))
        pos = end + 1

    logger.info(
        "[START] %s: %.2f MB (%d chunks x %d KB, %d workers)",
        dest_path.name,
        total_bytes / 1e6,
        len(chunks),
        chunk_kb,
        num_workers,
    )
    t0 = time.perf_counter()
    done_bytes = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as pool:
        futs = [pool.submit(_fetch_chunk, c) for c in chunks]
        step_report = max(1, len(chunks) // 10)
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            done_bytes += fut.result()
            if idx % step_report == 0 or idx == len(chunks):
                dt = max(time.perf_counter() - t0, 1e-3)
                rate = (done_bytes / 1e6) / dt
                pct = 100.0 * done_bytes / max(total_bytes, 1)
                logger.info(
                    "[%s] %5.1f%% (%.1f/%.1f MB) @ %.2f MB/s",
                    dest_path.name,
                    pct,
                    done_bytes / 1e6,
                    total_bytes / 1e6,
                    rate,
                )

    os.replace(tmp_path, dest_path)
    logger.info("[DONE] %s in %.1fs", dest_path.name, time.perf_counter() - t0)
    return dest_path


def main() -> None:
    default_out = get_data_root() / "mtd2025"
    parser = argparse.ArgumentParser(description="Download Zenodo MTD2025 dataset archives.")
    parser.add_argument("--out-dir", type=Path, default=default_out)
    parser.add_argument(
        "--files",
        nargs="+",
        default=["Readme.txt", "Dual_targets.csv", "Triple_targets.csv"],
        choices=list(ZENODO_MTD2025_FILES.keys()),
    )
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()

    for fname in args.files:
        parallel_download_file(
            ZENODO_MTD2025_FILES[fname], args.out_dir / fname, num_workers=args.workers
        )


if __name__ == "__main__":
    main()
