"""Dataset Downloader for NWPU-RESISC45.

Downloads the benchmark NWPU-RESISC45 dataset from Hugging Face, verifies its
cryptographic SHA-256 checksum, and extracts it to data/raw/NWPU-RESISC45/.
Features robust chunked resume and automated connection recovery.
"""

import os
import sys
import time
import hashlib
import zipfile
import shutil
from pathlib import Path
import requests
from tqdm import tqdm
import yaml

# Official dataset metadata
EXPECTED_SHA256 = "beeecd0b63656290ae6d65cf7763185b0c1c4c54a753ef8088d6fba3faaf1f53"
DOWNLOAD_URL = "https://huggingface.co/datasets/isaaccorley/resisc45/resolve/main/NWPU-RESISC45.zip"
DEFAULT_ZIP_PATH = Path("data/raw/NWPU-RESISC45.zip")
DEFAULT_EXTRACT_DIR = Path("data/raw/NWPU-RESISC45")


def calculate_sha256(filepath: Path, chunk_size: int = 1024 * 1024) -> str:
    """Calculate SHA-256 checksum of a file with progress display."""
    sha256 = hashlib.sha256()
    total_bytes = filepath.stat().st_size
    print(f"[Checksum] Computing SHA-256 for {filepath.name} ({total_bytes / (1024**2):.2f} MB)...")
    
    with open(filepath, "rb") as f:
        with tqdm(total=total_bytes, unit="B", unit_scale=True, desc="Hashing") as pbar:
            while True:
                data = f.read(chunk_size)
                if not data:
                    break
                sha256.update(data)
                pbar.update(len(data))
                
    return sha256.hexdigest()


def download_file_with_resume(url: str, dest_path: Path, max_retries: int = 20) -> Path:
    """Download a file with HTTP Range resume support, automatic retry recovery, and progress bar."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = dest_path.with_suffix(".zip.part")

    # First get total size via HEAD
    head_resp = requests.head(url, allow_redirects=True, timeout=30)
    head_resp.raise_for_status()
    total_size = int(head_resp.headers.get("Content-Length", 0))
    final_url = head_resp.url

    print(f"[Download] Target URL: {final_url[:70]}...")
    print(f"[Download] Total File Size: {total_size / (1024**2):.2f} MB")
    print(f"[Download] Destination: {dest_path}")

    chunk_size = 256 * 1024  # 256 KB chunks

    # If partial file already equals total size, skip to rename
    if temp_path.exists() and temp_path.stat().st_size == total_size:
        print("[Download] Partial file already reached complete size. Finalizing...")
        if dest_path.exists():
            dest_path.unlink()
        temp_path.rename(dest_path)
        return dest_path

    retries = 0
    with tqdm(
        total=total_size,
        initial=temp_path.stat().st_size if temp_path.exists() else 0,
        unit="B",
        unit_scale=True,
        desc=dest_path.name
    ) as pbar:
        while retries < max_retries:
            current_bytes = temp_path.stat().st_size if temp_path.exists() else 0
            if total_size > 0 and current_bytes >= total_size:
                break

            headers = {}
            if current_bytes > 0:
                headers["Range"] = f"bytes={current_bytes}-"
                print(f"\n[Download] Resuming connection from byte {current_bytes} ({current_bytes / (1024**2):.2f} MB)...")

            try:
                with requests.get(final_url, headers=headers, stream=True, timeout=45) as r:
                    if r.status_code in [200, 206]:
                        mode = "ab" if (r.status_code == 206 and current_bytes > 0) else "wb"
                        if mode == "wb" and current_bytes > 0:
                            # Server did not accept Range request, must restart
                            current_bytes = 0
                            pbar.reset(total=total_size)

                        with open(temp_path, mode) as f:
                            for chunk in r.iter_content(chunk_size=chunk_size):
                                if chunk:
                                    f.write(chunk)
                                    pbar.update(len(chunk))
                    elif r.status_code == 416:
                        # Range Not Satisfiable: file might already be complete
                        print("\n[Download] Received HTTP 416 (Range complete).")
                        break
                    else:
                        r.raise_for_status()

                # If loop completed normally, check if size reached
                if temp_path.stat().st_size >= total_size:
                    break

            except (requests.exceptions.RequestException, ConnectionError, Exception) as e:
                retries += 1
                curr_size = temp_path.stat().st_size if temp_path.exists() else 0
                print(f"\n[Warning] Connection interrupted at {curr_size / (1024**2):.2f} MB: {e}. Retrying ({retries}/{max_retries}) in 3s...")
                time.sleep(3)

    if not temp_path.exists() or temp_path.stat().st_size != total_size:
        raise RuntimeError(f"Download incomplete after {max_retries} attempts: {temp_path.stat().st_size}/{total_size} bytes.")

    if dest_path.exists():
        dest_path.unlink()
    temp_path.rename(dest_path)
    print(f"\n[Download] Successfully downloaded {dest_path.name} ({dest_path.stat().st_size / (1024**2):.2f} MB)")
    return dest_path


def extract_zip(zip_path: Path, target_dir: Path):
    """Extract NWPU-RESISC45 zip file ensuring clean directory structure."""
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Extraction] Extracting {zip_path.name} to {target_dir}...")

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        total_members = len(members)
        print(f"[Extraction] Total archive members: {total_members}")

        # Check if the zip already contains an outer 'NWPU-RESISC45/' prefix
        prefix = "NWPU-RESISC45/"
        has_prefix = any(m.filename.startswith(prefix) and len(m.filename) > len(prefix) for m in members)

        with tqdm(total=total_members, desc="Extracting", unit="files") as pbar:
            for member in members:
                rel_path = member.filename
                if has_prefix and rel_path.startswith(prefix):
                    rel_path = rel_path[len(prefix):]

                if not rel_path:
                    pbar.update(1)
                    continue

                dest_file = target_dir / rel_path
                if member.is_dir():
                    dest_file.mkdir(parents=True, exist_ok=True)
                else:
                    dest_file.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member) as source, open(dest_file, "wb") as target:
                        shutil.copyfileobj(source, target)
                pbar.update(1)

    print(f"[Extraction] Extraction finished successfully at {target_dir}")


def acquire_dataset(
    zip_path: Path = DEFAULT_ZIP_PATH,
    target_dir: Path = DEFAULT_EXTRACT_DIR,
    expected_sha256: str = EXPECTED_SHA256,
    url: str = DOWNLOAD_URL
) -> bool:
    """End-to-end dataset acquisition pipeline with strict verification."""
    print("=" * 65)
    print("NWPU-RESISC45 DATASET ACQUISITION PIPELINE")
    print("=" * 65)

    # Step 1: Check if ZIP already exists and is verified
    download_needed = True
    if zip_path.exists():
        print(f"[Check] Found existing archive at {zip_path}.")
        existing_sha256 = calculate_sha256(zip_path)
        if existing_sha256 == expected_sha256:
            print("[Check] Existing archive matches published SHA-256 checksum! Skipping download.")
            download_needed = False
        else:
            print(f"[Check] Existing archive checksum mismatch (found: {existing_sha256}, expected: {expected_sha256}). Re-downloading...")
            zip_path.unlink()

    # Step 2: Download if needed
    if download_needed:
        print(f"[Download] Starting download from {url}...")
        download_file_with_resume(url, zip_path)

        # Step 3: Verify SHA-256 checksum
        computed_sha256 = calculate_sha256(zip_path)
        print(f"[Verify] Expected SHA-256: {expected_sha256}")
        print(f"[Verify] Computed SHA-256: {computed_sha256}")

        if computed_sha256.lower() != expected_sha256.lower():
            err_msg = (
                f"CRITICAL ERROR: SHA-256 checksum mismatch!\n"
                f"Expected: {expected_sha256}\n"
                f"Computed: {computed_sha256}\n"
                f"The downloaded file is corrupted or untrusted. Halting pipeline."
            )
            print(err_msg, file=sys.stderr)
            raise ValueError(err_msg)
        print("[Verify] SHA-256 Checksum VERIFIED SUCCESSFULLY!")

    # Step 4: Extract dataset into target directory
    existing_images = list(target_dir.rglob("*.jpg"))
    if len(existing_images) == 31500:
        print(f"[Extract] All 31,500 images already extracted in {target_dir}. Skipping extraction.")
    else:
        extract_zip(zip_path, target_dir)

    print("=" * 65)
    print("DATASET ACQUISITION COMPLETE: ZIP PRESERVED & EXTRACTED")
    print("=" * 65)
    return True


if __name__ == "__main__":
    acquire_dataset()
