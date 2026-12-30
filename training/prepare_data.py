"""Fetch selected BraTS 2019 patients and turn them into training slices.

Reads single files out of the public Kaggle archive with HTTP range requests, so
only the chosen patients are downloaded instead of the whole dataset.

    python prepare_data.py <data_dir> [--train 100 --val 10 --test 20]
    python prepare_data.py <data_dir> --local <folder>     # dataset already on disk (Kaggle)

Safe to stop and re-run: finished patients are skipped.

Output
    <data_dir>/split.json          patient ids per split (fixed seed)
    <data_dir>/cases/<id>.npy      uint8 (5, SLICES, 192, 192): T1, T2, T1CE, FLAIR, SEG
    <data_dir>/raw_test/<id>/...   untouched .nii.gz files of the test patients
"""
import argparse
import gzip
import io
import json
import random
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

URL = ("https://www.kaggle.com/api/v1/datasets/download/"
       "aryashah2k/brain-tumor-segmentation-brats-2019?dataset_version_number=1")
MODS = ["t1", "t2", "t1ce", "flair"]      # same channel order as the notebook
SLICES = 96                               # central axial slices kept per patient
CROP = 192
SEED = 2019


class RemoteFile(io.RawIOBase):
    """Read-only, seekable view of a remote file, using range requests."""

    def __init__(self, url):
        self.url, self.pos, self.lock = url, 0, threading.Lock()
        self._resolve()

    def _resolve(self):
        req = urllib.request.Request(self.url, headers={"Range": "bytes=0-0"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    self.direct = r.geturl()
                    self.size = int(r.headers["Content-Range"].split("/")[1])
                return
            except OSError as e:                   # includes dropped connections
                error = e
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"could not reach the dataset: {error}")

    def fetch(self, start, length):
        end = min(start + length, self.size) - 1
        for attempt in range(6):
            try:
                req = urllib.request.Request(
                    self.direct, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                if len(data) == end - start + 1:
                    return data
            except urllib.error.HTTPError as e:
                if e.code in (400, 401, 403):      # signed link expired
                    with self.lock:
                        self._resolve()
            except OSError:
                pass
            time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"could not fetch bytes {start}-{end}")

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos if whence == 1 else self.size) + off
        return self.pos

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        buf[:n] = self.fetch(self.pos, n)
        self.pos += n
        return n


def read_member(remote, info):
    """Download and unpack one archive member, checking its CRC."""
    blob = remote.fetch(info.header_offset, 30 + 1024 + info.compress_size)
    name_len, extra_len = struct.unpack("<HH", blob[26:30])
    start = 30 + name_len + extra_len
    body = blob[start:start + info.compress_size]
    data = zlib.decompress(body, -15) if info.compress_type == zipfile.ZIP_DEFLATED else body
    if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
        raise ValueError(f"corrupt download: {info.filename}")
    return data


def list_local(root):
    """Same as list_cases, for an unpacked copy of the dataset."""
    cases = {}
    for f in Path(root).rglob("*.nii*"):
        if not f.is_file():
            continue
        kind = f.name.lower().split(".nii")[0].rsplit("_", 1)[-1]
        if kind in MODS + ["seg"]:
            cases.setdefault((f.parent.parent.name, f.parent.name), {})[kind] = f
    return {k: v for k, v in cases.items() if len(v) == 5 and k[0] in ("HGG", "LGG")}


def read_local(path):
    data = path.read_bytes()
    return gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data


def nifti_array(buf):
    """Minimal NIfTI-1 reader (little endian, the formats BraTS uses)."""
    if struct.unpack("<i", buf[:4])[0] != 348:
        raise ValueError("not a little-endian NIfTI-1 file")
    dims = struct.unpack("<8h", buf[40:56])
    dtype = {2: "<u1", 4: "<i2", 8: "<i4", 16: "<f4", 64: "<f8", 512: "<u2"}[
        struct.unpack("<h", buf[70:72])[0]]
    offset = int(struct.unpack("<f", buf[108:112])[0])
    shape = dims[1:4]
    return np.frombuffer(buf, dtype, int(np.prod(shape)), offset).reshape(shape, order="F")


def normalize(img):
    """The notebook's per-slice min-max scaling."""
    img = img.astype(np.float32)
    img = img - img.min()
    return img / (img.max() + 1e-8)


def to_slices(vols, seg):
    h, w, d = seg.shape
    y, x, z = (h - CROP) // 2, (w - CROP) // 2, (d - SLICES) // 2
    out = np.zeros((5, SLICES, CROP, CROP), np.uint8)
    for s in range(SLICES):
        for c, vol in enumerate(vols):
            img = normalize(vol[y:y + CROP, x:x + CROP, z + s])
            out[c, s] = np.round(img * 255)
        lab = seg[y:y + CROP, x:x + CROP, z + s]
        out[4, s] = np.where(lab == 4, 3, lab)
    return out


def list_cases(archive):
    cases = {}
    for info in archive.infolist():
        parts = info.filename.split("/")
        if len(parts) < 3 or not parts[-1].lower().endswith(".nii"):
            continue
        kind = parts[-1].lower()[:-4].rsplit("_", 1)[-1]
        if kind in MODS + ["seg"]:
            cases.setdefault((parts[-3], parts[-2]), {})[kind] = info
    return {k: v for k, v in cases.items() if len(v) == 5}


def make_split(cases, counts):
    """Patient-level split with the dataset's high/low-grade mix in every part."""
    rng = random.Random(SEED)
    pools = {g: sorted(c for gg, c in cases if gg == g) for g in ("HGG", "LGG")}
    for p in pools.values():
        rng.shuffle(p)
    split = {}
    for name, n in counts.items():
        low = round(n * 0.23)
        split[name] = [["HGG", pools["HGG"].pop()] for _ in range(n - low)]
        split[name] += [["LGG", pools["LGG"].pop()] for _ in range(low)]
    return split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--train", type=int, default=100)
    ap.add_argument("--val", type=int, default=10)
    ap.add_argument("--test", type=int, default=20)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--local", type=Path)
    a = ap.parse_args()

    (a.data_dir / "cases").mkdir(parents=True, exist_ok=True)
    if a.local:
        cases = list_local(a.local)
        read, size = read_local, lambda i: i.stat().st_size
    else:
        remote = RemoteFile(URL)
        cases = list_cases(zipfile.ZipFile(io.BufferedReader(remote, 1 << 20)))
        read, size = (lambda i: read_member(remote, i)), lambda i: i.compress_size
    print(f"{len(cases)} complete patients found", flush=True)

    split_file = a.data_dir / "split.json"
    if split_file.exists():
        split = json.loads(split_file.read_text())
    else:
        split = make_split(cases, {"test": a.test, "val": a.val, "train": a.train})
        split_file.write_text(json.dumps(split, indent=1))

    todo = [(part, g, c) for part in ("test", "val", "train") for g, c in split[part]]
    need = sum(size(i) for _, g, c in todo for i in cases[(g, c)].values())
    print(f"{len(todo)} patients selected, {need / 1e9:.2f} GB to read", flush=True)

    def one(job):
        part, grade, cid = job
        dest = a.data_dir / "cases" / f"{cid}.npy"
        if dest.exists():
            return cid, 0
        bufs = {k: read(i) for k, i in cases[(grade, cid)].items()}
        if part == "test":
            raw = a.data_dir / "raw_test" / cid
            raw.mkdir(parents=True, exist_ok=True)
            for k, b in bufs.items():
                (raw / f"{k}.nii.gz").write_bytes(gzip.compress(b, 6))
        arr = to_slices([nifti_array(bufs[m]) for m in MODS], nifti_array(bufs["seg"]))
        tmp = dest.with_suffix(".part")
        with open(tmp, "wb") as f:
            np.save(f, arr)
        tmp.replace(dest)
        return cid, sum(size(i) for i in cases[(grade, cid)].values())

    t0, got, failed = time.time(), 0, []
    with ThreadPoolExecutor(a.workers) as ex:
        jobs = {ex.submit(one, j): j for j in todo}
        for n, fut in enumerate(as_completed(jobs), 1):
            try:
                got += fut.result()[1]
            except Exception as e:                 # report it, keep the others going
                failed.append(jobs[fut][2])
                print("FAILED", jobs[fut][2], repr(e), flush=True)
            if n % 10 == 0 or n == len(todo):
                dt = time.time() - t0
                print(f"{n}/{len(todo)}  {got / 1e6:.0f} MB  {got / 1e6 / dt:.1f} MB/s  "
                      f"{dt:.0f}s", flush=True)
    if failed:
        sys.exit(f"{len(failed)} patients failed; run again to retry: {failed}")
    print("done", flush=True)


if __name__ == "__main__":
    main()
