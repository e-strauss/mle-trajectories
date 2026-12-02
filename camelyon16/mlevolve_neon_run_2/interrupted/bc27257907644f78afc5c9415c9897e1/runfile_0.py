import os
os.sched_setaffinity(0, {0, 1, 32, 2, 33, 34, 3, 35, 4, 36, 5, 37, 6, 38, 7, 39})
import copy
import csv
import gc
import io
import json
import math
import os
import pickle
import random
import re
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zlib
from collections import OrderedDict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import RobustScaler
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

try:
    import requests
    from requests.adapters import HTTPAdapter
except ImportError:
    requests = None

try:
    import imagecodecs
except ImportError:
    imagecodecs = None


# =============================================================================
# 0. Configuration, Seeds & Directory Setup
# =============================================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"

INPUT_DIR = Path("./input")
WORKING_DIR = Path("./working")
SUBMISSION_DIR = Path("./submission")

CACHE_DIR = WORKING_DIR / "cache"
TISSUE_MASK_DIR = WORKING_DIR / "tissue_masks"
COARSE_TILE_DIR = WORKING_DIR / "train_coarse_tiles_v4"
FINE_PATCH_DIR = WORKING_DIR / "train_fine_patches_v4"
FINE_CTX_DIR_v4 = WORKING_DIR / "train_fine_ctx_v4"
FINE_CTX_DIR = FINE_CTX_DIR_v4
HNM_COARSE_DIR = WORKING_DIR / "hnm_coarse_tiles_v4"
HNM_FINE_DIR = WORKING_DIR / "hnm_fine_patches_v4"
HNM_FINE_CTX_DIR = WORKING_DIR / "hnm_fine_ctx_v4"

for d in [
    WORKING_DIR,
    SUBMISSION_DIR,
    CACHE_DIR,
    TISSUE_MASK_DIR,
    COARSE_TILE_DIR,
    FINE_PATCH_DIR,
    FINE_CTX_DIR_v4,
    HNM_COARSE_DIR,
    HNM_FINE_DIR,
    HNM_FINE_CTX_DIR,
]:
    d.mkdir(parents=True, exist_ok=True)

DATA_CONFIG = {
    "s3_region": "us-west-2",
    "thumb_target_mpp": 24.0,  # ~64x-128x downsampled for fast whole-slide tissue mask
    "thumb_max_dim": 2048,  # Cap thumbnail dimension for speed & uniform processing
    "coarse_target_mpp": 0.95,  # ~10x (~level 2, 200um micrometastasis ~= 210 px)
    "fine_target_mpp": 0.48,  # ~20x (~level 1, clear nuclear pleomorphism & chromatin)
    "coarse_tile_size": 512,  # Coarse dense segmentation tile size (px at coarse_level)
    "fine_patch_size": 256,  # High-res refinement patch size (px at fine_level)
    "max_workers": 36,  # Concurrent S3 streaming threads
    "coarse_pos_per_slide": 44,  # Max positive coarse tiles per positive slide
    "coarse_hard_neg_per_pos": 16,  # Hard negatives on complete positive slides
    "coarse_neg_per_normal": 34,  # Hard+border+random negatives per normal slide
    "fine_pos_per_slide": 46,  # Max positive fine patches per positive slide
    "fine_hard_neg_per_pos": 18,  # Hard negative fine patches on complete positive slides
    "fine_neg_per_normal": 36,  # Hard+border+random fine patches per normal slide
    "ignore_mask_value": 255,  # Ignore label for unannotated tissue on partial slides
}

IGNORE_INDEX = int(DATA_CONFIG["ignore_mask_value"])

SCORER_PATH = "/data/estrauss-ldap/camelyon16-v2/scripts/score_validation.py"
VAL_PRED_PATH = WORKING_DIR / "validation_predictions.csv"
VAL_SCORE_PATH = WORKING_DIR / "validation_score.json"
SUBMISSION_PATH = SUBMISSION_DIR / "submission_bc27257907644f78afc5c9415c9897e1.csv"
COARSE_R1_CKPT_PATH = WORKING_DIR / "coarse_r1_best.pt"
COARSE_R2_CKPT_PATH = WORKING_DIR / "coarse_r2_best.pt"
COARSE_CKPT_PATH = WORKING_DIR / "coarse_best.pt"
FINE_CKPT_PATH = WORKING_DIR / "fine_best.pt"
COARSE_FOLD_R1_CKPTS = [WORKING_DIR / f"coarse_f{k}_r1_best.pt" for k in range(2)]
COARSE_FOLD_R2_CKPTS = [WORKING_DIR / f"coarse_f{k}_r2_best.pt" for k in range(2)]
COARSE_FOLD_CKPTS = [WORKING_DIR / f"coarse_f{k}_best.pt" for k in range(2)]
FINE_FOLD_CKPTS = [WORKING_DIR / f"fine_f{k}_best.pt" for k in range(2)]


# =============================================================================
# 1. Load & Validate Competition Manifests (Strict Fixed Split Enforcement)
# =============================================================================
train_manifest = pd.read_csv(INPUT_DIR / "train.csv")
test_manifest = pd.read_csv(INPUT_DIR / "test.csv")
sample_submission = pd.read_csv(INPUT_DIR / "sample_submission.csv")
dataset_info = pd.read_csv(INPUT_DIR / "dataset_info.csv")

# Strict split separation FIRST to guarantee zero data leakage
train_df = train_manifest[train_manifest["split"] == "train"].reset_index(drop=True)
val_df = train_manifest[train_manifest["split"] == "validation"].reset_index(drop=True)
test_df = test_manifest.copy().reset_index(drop=True)

# Sanity checks on splits and submission alignment
assert len(train_df) == 216, f"Expected 216 train slides, got {len(train_df)}"
assert len(val_df) == 54, f"Expected 54 validation slides, got {len(val_df)}"
assert len(test_df) == 129, f"Expected 129 test slides, got {len(test_df)}"
assert set(train_df["slide_id"]).isdisjoint(
    set(val_df["slide_id"])
), "Train/val slide overlap!"
assert set(train_df["slide_id"]).isdisjoint(
    set(test_df["slide_id"])
), "Train/test slide overlap!"
assert set(val_df["slide_id"]).isdisjoint(
    set(test_df["slide_id"])
), "Val/test slide overlap!"
assert list(test_df["slide_id"]) == list(
    sample_submission["slide_id"]
), "Test/sample_submission order mismatch!"
assert list(sample_submission.columns) == [
    "slide_id",
    "detections",
], "Unexpected submission columns!"

# Strip annotation/label columns from validation dataframe used for any image-processing loop
# so validation XMLs and labels can NEVER accidentally be accessed during preprocessing/inference.
val_inference_df = val_df[["slide_id", "image_uri"]].copy()
test_inference_df = test_df[["slide_id", "image_uri"]].copy()
all_slides_df = pd.concat(
    [
        train_df[["slide_id", "image_uri"]].assign(split="train"),
        val_inference_df.assign(split="validation"),
        test_inference_df.assign(split="test"),
    ],
    ignore_index=True,
)

print(
    f"[Manifests] Train={len(train_df)} (pos={int((train_df['label']==1).sum())}, "
    f"partial={int((train_df['annotation_status']=='partial').sum())}, "
    f"neg={int((train_df['label']==0).sum())}) | "
    f"Val={len(val_df)} | Test={len(test_df)}"
)


# =============================================================================
# 2. Remote Anonymous S3 HTTP Range Reader & Lazy BigTIFF/TIFF WSI Decoder
# =============================================================================
_thread_local = threading.local()


def s3_uri_to_https(s3_uri: str, region: str = "us-west-2") -> str:
    """Convert anonymous s3://bucket/key URI to virtual-hosted HTTPS URL."""
    if s3_uri.startswith("http://") or s3_uri.startswith("https://"):
        return s3_uri
    assert s3_uri.startswith("s3://"), f"Unexpected URI format: {s3_uri}"
    without_scheme = s3_uri[5:]
    bucket, key = without_scheme.split("/", 1)
    encoded_key = urllib.parse.quote(key, safe="/-_.~")
    return f"https://{bucket}.s3.{region}.amazonaws.com/{encoded_key}"


def _get_http_session():
    if requests is None:
        return None
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=64, pool_maxsize=64)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _thread_local.session = sess
    return sess


def http_get_bytes(
    url: str,
    start: int = None,
    end: int = None,
    max_retries: int = 5,
    timeout: int = 20,
):
    """Fetch byte range [start, end] (inclusive) or full object with exponential backoff."""
    headers = {}
    if start is not None and end is not None:
        headers["Range"] = f"bytes={start}-{end}"

    last_err = None
    for attempt in range(max_retries):
        try:
            sess = _get_http_session()
            if sess is not None:
                resp = sess.get(url, headers=headers, timeout=timeout)
                if resp.status_code in (200, 206):
                    return resp.content, resp.headers.get("Content-Range", "")
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"Transient HTTP {resp.status_code}")
                resp.raise_for_status()
            else:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = resp.read()
                    cr = resp.headers.get("Content-Range", "")
                    return data, cr
        except Exception as exc:
            last_err = exc
            time.sleep(min(8.0, 0.4 * (2**attempt) + random.uniform(0.0, 0.25)))
    raise RuntimeError(f"Failed HTTP GET {url} range=({start},{end}): {last_err}")


class HTTPRangeReader:
    """Block-cached byte-range reader over remote S3 objects (no bulk download)."""

    def __init__(
        self,
        uri: str,
        block_size: int = 65536,
        max_blocks: int = 96,
        region: str = "us-west-2",
    ):
        self.uri = uri
        self.url = s3_uri_to_https(uri, region=region)
        self.block_size = block_size
        self.max_blocks = max_blocks
        self._cache = OrderedDict()
        self._lock = threading.Lock()
        self.size = None

        # Bootstrap: single range request fetches total size + first 64KB (TIFF header)
        data, content_range = http_get_bytes(self.url, 0, block_size - 1)
        if "/" in content_range:
            try:
                self.size = int(content_range.split("/")[-1])
            except ValueError:
                self.size = len(data)
        else:
            self.size = len(data)
        self._cache[0] = data

    def _get_block(self, block_idx: int) -> bytes:
        with self._lock:
            if block_idx in self._cache:
                self._cache.move_to_end(block_idx)
                return self._cache[block_idx]

        start = block_idx * self.block_size
        if self.size is not None and start >= self.size:
            return b""
        end = start + self.block_size - 1
        if self.size is not None:
            end = min(end, self.size - 1)
        data, _ = http_get_bytes(self.url, start, end)

        with self._lock:
            self._cache[block_idx] = data
            self._cache.move_to_end(block_idx)
            while len(self._cache) > self.max_blocks:
                self._cache.popitem(last=False)
        return data

    def read_at(self, offset: int, length: int) -> bytes:
        if length <= 0 or (self.size is not None and offset >= self.size):
            return b""
        if self.size is not None:
            length = min(length, self.size - offset)

        # Direct range read for large contiguous fetches (e.g., TileOffsets arrays or large tiles)
        if length > self.block_size * 2:
            data, _ = http_get_bytes(self.url, offset, offset + length - 1)
            return data

        first_block = offset // self.block_size
        last_block = (offset + length - 1) // self.block_size
        if first_block == last_block:
            blk = self._get_block(first_block)
            rel = offset - first_block * self.block_size
            return blk[rel : rel + length]

        parts = []
        remaining = length
        curr = offset
        while remaining > 0:
            bidx = curr // self.block_size
            blk = self._get_block(bidx)
            rel = curr - bidx * self.block_size
            take = min(remaining, len(blk) - rel)
            if take <= 0:
                break
            parts.append(blk[rel : rel + take])
            curr += take
            remaining -= take
        return b"".join(parts)


# TIFF type sizes and struct format codes
_TIFF_TYPES = {
    1: ("B", 1),  # BYTE
    2: ("c", 1),  # ASCII
    3: ("H", 2),  # SHORT
    4: ("I", 4),  # LONG
    5: ("II", 8),  # RATIONAL
    6: ("b", 1),  # SBYTE
    7: ("B", 1),  # UNDEFINED
    8: ("h", 2),  # SSHORT
    9: ("i", 4),  # SLONG
    10: ("ii", 8),  # SRATIONAL
    11: ("f", 4),  # FLOAT
    12: ("d", 8),  # DOUBLE
    16: ("Q", 8),  # LONG8
    17: ("q", 8),  # SLONG8
    18: ("Q", 8),  # IFD8
}


def _decode_jpeg_tile(
    tile_bytes: bytes,
    jpeg_tables: bytes,
    photometric: int,
    expected_w: int,
    expected_h: int,
) -> np.ndarray:
    """Decode JPEG-compressed TIFF tile (handling JPEGTables and YCbCr/RGB colorspace)."""
    if imagecodecs is not None:
        try:
            if photometric == 6:
                arr = imagecodecs.jpeg_decode(
                    tile_bytes,
                    tables=jpeg_tables if jpeg_tables else None,
                    colorspace="YCBCR",
                    outcolorspace="RGB",
                )
            elif photometric == 2:
                arr = imagecodecs.jpeg_decode(
                    tile_bytes,
                    tables=jpeg_tables if jpeg_tables else None,
                    colorspace="RGB",
                    outcolorspace="RGB",
                )
            else:
                arr = imagecodecs.jpeg_decode(
                    tile_bytes,
                    tables=jpeg_tables if jpeg_tables else None,
                    outcolorspace="RGB",
                )
            if arr.ndim == 2:
                arr = np.repeat(arr[..., None], 3, axis=-1)
            return arr
        except Exception:
            pass

    # Pillow fallback with TIFF Tech Note 2 JPEGTables merging
    buf = tile_bytes
    if jpeg_tables and len(jpeg_tables) >= 4 and tile_bytes[:2] == b"\xff\xd8":
        tbl = jpeg_tables[:-2] if jpeg_tables.endswith(b"\xff\xd9") else jpeg_tables
        buf = tbl + tile_bytes[2:]

    # If TIFF specifies Photometric=2 (RGB) without Adobe APP14 marker, inject Adobe RGB APP14
    # so libjpeg does not misinterpret RGB components as YCbCr.
    if photometric == 2 and buf[:2] == b"\xff\xd8" and b"Adobe" not in buf[:128]:
        app14_rgb = b"\xff\xee\x00\x0eAdobe\x00\x64\x00\x00\x00\x00\x00"
        buf = buf[:2] + app14_rgb + buf[2:]

    with Image.open(io.BytesIO(buf)) as im:
        if im.mode != "RGB":
            im = im.convert("RGB")
        arr = np.asarray(im, dtype=np.uint8)
    if arr.shape[0] != expected_h or arr.shape[1] != expected_w:
        out = np.full((expected_h, expected_w, 3), 255, dtype=np.uint8)
        h = min(expected_h, arr.shape[0])
        w = min(expected_w, arr.shape[1])
        out[:h, :w] = arr[:h, :w]
        return out
    return arr


class RemoteWSI:
    """
    Lazy, thread-safe multi-resolution pyramidal BigTIFF/TIFF reader over remote S3.
    Reads ONLY requested IFD headers and compressed image tiles on-demand.
    """

    def __init__(
        self, image_uri: str, region: str = "us-west-2", max_tile_cache: int = 2048
    ):
        self.image_uri = image_uri
        self.reader = HTTPRangeReader(
            image_uri, block_size=65536, max_blocks=96, region=region
        )
        self._tile_cache = OrderedDict()
        self._tile_lock = threading.Lock()
        self._inflight_tiles = {}
        self._table_lock = threading.Lock()
        self._max_tile_cache = max_tile_cache
        self._parse_header_and_ifds()

    def _read_tag_values(self, tag_info):
        """Lazily resolve a TIFF tag's full value array."""
        t_type, count, inline_bytes, value_offset = tag_info
        if t_type not in _TIFF_TYPES:
            return None
        fmt_char, unit_size = _TIFF_TYPES[t_type]
        total_bytes = count * unit_size
        raw = (
            inline_bytes[:total_bytes]
            if inline_bytes is not None
            else self.reader.read_at(value_offset, total_bytes)
        )

        if t_type == 2:  # ASCII
            return raw.rstrip(b"\x00").decode("latin1", errors="replace")
        if t_type == 7:  # UNDEFINED bytes (e.g. JPEGTables)
            return raw
        if t_type in (5, 10):  # RATIONAL / SRATIONAL
            sub = fmt_char[0]
            vals = struct.unpack(self.endian + f"{count * 2}{sub}", raw)
            return [(vals[2 * i], vals[2 * i + 1]) for i in range(count)]
        vals = struct.unpack(self.endian + f"{count}{fmt_char}", raw)
        return vals[0] if count == 1 else list(vals)

    def _parse_header_and_ifds(self):
        hdr = self.reader.read_at(0, 16)
        bo = hdr[:2]
        if bo == b"II":
            self.endian = "<"
        elif bo == b"MM":
            self.endian = ">"
        else:
            raise ValueError(f"Not a valid TIFF header for {self.image_uri}: {bo!r}")

        magic = struct.unpack(self.endian + "H", hdr[2:4])[0]
        if magic == 42:
            self.is_bigtiff = False
            ifd_offset = struct.unpack(self.endian + "I", hdr[4:8])[0]
        elif magic == 43:
            self.is_bigtiff = True
            offset_size = struct.unpack(self.endian + "H", hdr[4:6])[0]
            if offset_size != 8:
                raise ValueError(f"Unsupported BigTIFF offset size {offset_size}")
            ifd_offset = struct.unpack(self.endian + "Q", hdr[8:16])[0]
        else:
            raise ValueError(f"Unknown TIFF magic {magic} for {self.image_uri}")

        raw_pages = []
        visited = set()
        inline_limit = 8 if self.is_bigtiff else 4
        entry_size = 20 if self.is_bigtiff else 12

        # Eagerly parse only lightweight scalar tags; defer large arrays (TileOffsets, JPEGTables)
        scalar_tags = {
            254,
            256,
            257,
            258,
            259,
            262,
            270,
            277,
            278,
            282,
            283,
            296,
            322,
            323,
        }
        lazy_tags = {273, 279, 324, 325, 347}

        while ifd_offset != 0 and ifd_offset not in visited and len(raw_pages) < 64:
            visited.add(ifd_offset)
            if self.is_bigtiff:
                num_entries = struct.unpack(
                    self.endian + "Q", self.reader.read_at(ifd_offset, 8)
                )[0]
                entries_buf = self.reader.read_at(
                    ifd_offset + 8, num_entries * entry_size + 8
                )
                next_ifd = struct.unpack(
                    self.endian + "Q", entries_buf[num_entries * entry_size :]
                )[0]
            else:
                num_entries = struct.unpack(
                    self.endian + "H", self.reader.read_at(ifd_offset, 2)
                )[0]
                entries_buf = self.reader.read_at(
                    ifd_offset + 2, num_entries * entry_size + 4
                )
                next_ifd = struct.unpack(
                    self.endian + "I", entries_buf[num_entries * entry_size :]
                )[0]

            page_tags = {}
            page_lazy = {}
            for i in range(num_entries):
                ent = entries_buf[i * entry_size : (i + 1) * entry_size]
                if self.is_bigtiff:
                    tag, t_type, count = struct.unpack(self.endian + "HHQ", ent[:12])
                    val_field = ent[12:20]
                    val_offset = struct.unpack(self.endian + "Q", val_field)[0]
                else:
                    tag, t_type, count = struct.unpack(self.endian + "HHI", ent[:8])
                    val_field = ent[8:12]
                    val_offset = struct.unpack(self.endian + "I", val_field)[0]

                if tag not in scalar_tags and tag not in lazy_tags:
                    continue
                if t_type not in _TIFF_TYPES:
                    continue
                unit_size = _TIFF_TYPES[t_type][1]
                inline_bytes = (
                    val_field if (count * unit_size <= inline_limit) else None
                )
                info = (t_type, count, inline_bytes, val_offset)
                if tag in scalar_tags:
                    page_tags[tag] = self._read_tag_values(info)
                else:
                    page_lazy[tag] = info

            w = page_tags.get(256)
            h = page_tags.get(257)
            spp = page_tags.get(277, 1)
            if isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0:
                is_tiled = 322 in page_tags and 323 in page_tags and 324 in page_lazy
                raw_pages.append(
                    {
                        "width": int(w),
                        "height": int(h),
                        "samples_per_pixel": int(spp),
                        "compression": int(page_tags.get(259, 1)),
                        "photometric": int(page_tags.get(262, 2)),
                        "tile_width": int(page_tags.get(322, 0)) if is_tiled else 0,
                        "tile_height": int(page_tags.get(323, 0)) if is_tiled else 0,
                        "rows_per_strip": int(page_tags.get(278, h)),
                        "is_tiled": is_tiled,
                        "x_resolution": page_tags.get(282),
                        "y_resolution": page_tags.get(283),
                        "resolution_unit": int(page_tags.get(296, 1)),
                        "description": (
                            page_tags.get(270, "")
                            if isinstance(page_tags.get(270), str)
                            else ""
                        ),
                        "lazy": page_lazy,
                        "_offsets": None,
                        "_bytecounts": None,
                        "_jpeg_tables": None,
                    }
                )
            ifd_offset = next_ifd

        # Filter to true RGB image pyramid levels matching Level-0 aspect ratio
        rgb_pages = [p for p in raw_pages if p["samples_per_pixel"] == 3]
        if not rgb_pages:
            raise RuntimeError(f"No RGB image pages found in {self.image_uri}")

        rgb_pages.sort(
            key=lambda p: (p["width"] * p["height"], 1 if p["is_tiled"] else 0),
            reverse=True,
        )
        lvl0 = rgb_pages[0]
        w0, h0 = lvl0["width"], lvl0["height"]
        ar0 = w0 / float(h0)

        pyramid = []
        seen_dims = set()
        for p in rgb_pages:
            dims = (p["width"], p["height"])
            if dims in seen_dims:
                continue
            ar = p["width"] / float(p["height"])
            # Allow slightly looser AR tolerance on very small levels due to integer floor/ceil
            tol = 0.05 if min(p["width"], p["height"]) >= 256 else 0.15
            if abs(ar / ar0 - 1.0) <= tol:
                p["downsample_x"] = w0 / float(p["width"])
                p["downsample_y"] = h0 / float(p["height"])
                p["downsample"] = 0.5 * (p["downsample_x"] + p["downsample_y"])
                pyramid.append(p)
                seen_dims.add(dims)

        self.levels = pyramid
        self.level0_width = w0
        self.level0_height = h0
        self.mpp_x, self.mpp_y = self._extract_level0_mpp(lvl0)
        for p in self.levels:
            p["mpp_x"] = self.mpp_x * p["downsample_x"]
            p["mpp_y"] = self.mpp_y * p["downsample_y"]

    @staticmethod
    def _extract_level0_mpp(lvl0: dict):
        """Extract physical microns-per-pixel from TIFF resolution tags or ImageDescription."""
        mpp_x, mpp_y = None, None
        unit = lvl0.get("resolution_unit", 1)
        xres = lvl0.get("x_resolution")
        yres = lvl0.get("y_resolution")

        def _rat_to_float(val):
            if isinstance(val, tuple) and len(val) == 2 and val[1] != 0:
                return float(val[0]) / float(val[1])
            if (
                isinstance(val, list)
                and len(val) > 0
                and isinstance(val[0], tuple)
                and val[0][1] != 0
            ):
                return float(val[0][0]) / float(val[0][1])
            return None

        xr = _rat_to_float(xres)
        yr = _rat_to_float(yres)
        if xr and yr and xr > 0 and yr > 0:
            if unit == 3:  # centimeter -> 10,000 um
                cand_x, cand_y = 10000.0 / xr, 10000.0 / yr
                if 0.08 <= cand_x <= 2.5 and 0.08 <= cand_y <= 2.5:
                    mpp_x, mpp_y = cand_x, cand_y
            elif unit == 2:  # inch -> 25,400 um
                cand_x, cand_y = 25400.0 / xr, 25400.0 / yr
                if 0.08 <= cand_x <= 2.5 and 0.08 <= cand_y <= 2.5:
                    mpp_x, mpp_y = cand_x, cand_y

        # Fallback: parse ImageDescription if present
        if mpp_x is None:
            desc = lvl0.get("description", "")
            m = re.search(r"MPP\s*=\s*([0-9.]+)", desc, flags=re.IGNORECASE)
            if m:
                val = float(m.group(1))
                if 0.08 <= val <= 2.5:
                    mpp_x, mpp_y = val, val
            else:
                mx = re.search(r'PhysicalSizeX="([0-9.]+)"', desc)
                my = re.search(r'PhysicalSizeY="([0-9.]+)"', desc)
                if mx and my:
                    vx, vy = float(mx.group(1)), float(my.group(1))
                    if 0.08 <= vx <= 2.5 and 0.08 <= vy <= 2.5:
                        mpp_x, mpp_y = vx, vy

        # Canonical CAMELYON16 fallback only if headers lack valid physical spacing
        if mpp_x is None:
            mpp_x, mpp_y = 0.243, 0.243
        return float(mpp_x), float(mpp_y)

    def select_level_for_mpp(self, target_mpp: float, max_dim: int = None) -> int:
        """Select pyramid level closest in log-scale to target physical MPP."""
        candidates = list(range(len(self.levels)))
        if max_dim is not None:
            within = [
                i
                for i in candidates
                if max(self.levels[i]["width"], self.levels[i]["height"]) <= max_dim
            ]
            if within:
                candidates = within
        best = min(
            candidates,
            key=lambda i: abs(
                math.log(max(self.levels[i]["mpp_x"], 1e-6) / target_mpp)
            ),
        )
        return int(best)

    def get_metadata_dict(self) -> dict:
        return {
            "image_uri": self.image_uri,
            "level0_width": self.level0_width,
            "level0_height": self.level0_height,
            "mpp_x": round(self.mpp_x, 6),
            "mpp_y": round(self.mpp_y, 6),
            "num_levels": len(self.levels),
            "thumb_level": self.select_level_for_mpp(
                DATA_CONFIG["thumb_target_mpp"], DATA_CONFIG["thumb_max_dim"]
            ),
            "coarse_level": self.select_level_for_mpp(DATA_CONFIG["coarse_target_mpp"]),
            "fine_level": self.select_level_for_mpp(DATA_CONFIG["fine_target_mpp"]),
            "levels": [
                {
                    "level": idx,
                    "width": p["width"],
                    "height": p["height"],
                    "tile_width": p["tile_width"],
                    "tile_height": p["tile_height"],
                    "is_tiled": p["is_tiled"],
                    "compression": p["compression"],
                    "photometric": p["photometric"],
                    "downsample_x": round(p["downsample_x"], 6),
                    "downsample_y": round(p["downsample_y"], 6),
                    "mpp_x": round(p["mpp_x"], 6),
                    "mpp_y": round(p["mpp_y"], 6),
                }
                for idx, p in enumerate(self.levels)
            ],
        }

    def _ensure_level_tables(self, level: int):
        p = self.levels[level]
        if p["_offsets"] is not None:
            return
        with self._table_lock:
            if p["_offsets"] is not None:
                return
            lazy = p["lazy"]
            if p["is_tiled"]:
                offs = self._read_tag_values(lazy[324])
                cnts = self._read_tag_values(lazy[325])
            else:
                offs = self._read_tag_values(lazy[273])
                cnts = self._read_tag_values(lazy[279])
            if isinstance(offs, int):
                offs = [offs]
            if isinstance(cnts, int):
                cnts = [cnts]
            p["_jpeg_tables"] = (
                self._read_tag_values(lazy[347]) if 347 in lazy else None
            )
            p["_bytecounts"] = cnts
            p["_offsets"] = offs

    def _decode_chunk(
        self, raw: bytes, p: dict, expected_w: int, expected_h: int
    ) -> np.ndarray:
        comp = p["compression"]
        if comp in (6, 7):  # JPEG
            return _decode_jpeg_tile(
                raw, p["_jpeg_tables"], p["photometric"], expected_w, expected_h
            )
        if comp == 1:  # Uncompressed
            arr = np.frombuffer(raw, dtype=np.uint8)
            return arr[: expected_h * expected_w * 3].reshape(expected_h, expected_w, 3)
        if comp in (8, 32946):  # Deflate
            dec = zlib.decompress(raw)
            arr = np.frombuffer(dec, dtype=np.uint8)
            return arr[: expected_h * expected_w * 3].reshape(expected_h, expected_w, 3)
        if comp == 5 and imagecodecs is not None:  # LZW
            dec = imagecodecs.lzw_decode(raw)
            arr = np.frombuffer(dec, dtype=np.uint8)
            return arr[: expected_h * expected_w * 3].reshape(expected_h, expected_w, 3)
        if comp in (33003, 33005):  # JPEG2000
            if imagecodecs is not None:
                return imagecodecs.jpeg2k_decode(raw)
            with Image.open(io.BytesIO(raw)) as im:
                return np.asarray(im.convert("RGB"), dtype=np.uint8)
        raise NotImplementedError(
            f"Unsupported TIFF compression={comp} in {self.image_uri}"
        )

    def _get_tile(self, level: int, tx: int, ty: int) -> np.ndarray:
        """Thread-safe single-flight tile fetcher: overlapping crops download each S3 TIFF tile at most once."""
        key = (level, tx, ty)
        while True:
            with self._tile_lock:
                if key in self._tile_cache:
                    self._tile_cache.move_to_end(key)
                    return self._tile_cache[key]
                inflight_ev = self._inflight_tiles.get(key)
                if inflight_ev is None:
                    inflight_ev = threading.Event()
                    self._inflight_tiles[key] = inflight_ev
                    is_fetcher = True
                else:
                    is_fetcher = False

            if not is_fetcher:
                inflight_ev.wait()
                continue

            try:
                p = self.levels[level]
                self._ensure_level_tables(level)
                tw, th = p["tile_width"], p["tile_height"]
                ntx = (p["width"] + tw - 1) // tw
                tile_idx = ty * ntx + tx

                if tile_idx < 0 or tile_idx >= len(p["_offsets"]):
                    tile = np.full((th, tw, 3), 255, dtype=np.uint8)
                else:
                    offset = p["_offsets"][tile_idx]
                    bcount = p["_bytecounts"][tile_idx]
                    if offset == 0 or bcount == 0:
                        tile = np.full((th, tw, 3), 255, dtype=np.uint8)
                    else:
                        end_byte = offset + bcount - 1
                        if self.reader.size is not None:
                            end_byte = min(end_byte, self.reader.size - 1)
                        raw, _ = http_get_bytes(self.reader.url, offset, end_byte)
                        tile = self._decode_chunk(raw, p, tw, th)

                with self._tile_lock:
                    self._tile_cache[key] = tile
                    self._tile_cache.move_to_end(key)
                    while len(self._tile_cache) > self._max_tile_cache:
                        self._tile_cache.popitem(last=False)
                    self._inflight_tiles.pop(key, None)
                    inflight_ev.set()
                return tile
            except Exception:
                with self._tile_lock:
                    self._inflight_tiles.pop(key, None)
                    inflight_ev.set()
                raise

    def read_region_level(
        self, level: int, x: int, y: int, width: int, height: int
    ) -> np.ndarray:
        """
        Read RGB region (width x height) at given pyramid level starting at (x, y) in level pixels.
        Out-of-bounds areas are padded cleanly with white (255, 255, 255).
        """
        p = self.levels[level]
        lw, lh = p["width"], p["height"]
        out = np.full((height, width, 3), 255, dtype=np.uint8)

        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(lw, x + width)
        y1 = min(lh, y + height)
        if x1 <= x0 or y1 <= y0:
            return out

        if p["is_tiled"]:
            tw, th = p["tile_width"], p["tile_height"]
            tx0, tx1 = x0 // tw, (x1 - 1) // tw
            ty0, ty1 = y0 // th, (y1 - 1) // th
            for ty in range(ty0, ty1 + 1):
                for tx in range(tx0, tx1 + 1):
                    tile = self._get_tile(level, tx, ty)
                    tile_x0 = tx * tw
                    tile_y0 = ty * th
                    ix0 = max(x0, tile_x0)
                    iy0 = max(y0, tile_y0)
                    ix1 = min(x1, tile_x0 + tw)
                    iy1 = min(y1, tile_y0 + th)
                    out[iy0 - y : iy1 - y, ix0 - x : ix1 - x] = tile[
                        iy0 - tile_y0 : iy1 - tile_y0, ix0 - tile_x0 : ix1 - tile_x0
                    ]
        else:
            # Stripped level fallback
            self._ensure_level_tables(level)
            rps = max(1, p["rows_per_strip"])
            s0, s1 = y0 // rps, (y1 - 1) // rps
            for sidx in range(s0, s1 + 1):
                sy0 = sidx * rps
                sh = min(rps, lh - sy0)
                offset = p["_offsets"][sidx]
                bcount = p["_bytecounts"][sidx]
                if offset == 0 or bcount == 0:
                    strip = np.full((sh, lw, 3), 255, dtype=np.uint8)
                else:
                    raw = self.reader.read_at(offset, bcount)
                    strip = self._decode_chunk(raw, p, lw, sh)
                iy0 = max(y0, sy0)
                iy1 = min(y1, sy0 + sh)
                out[iy0 - y : iy1 - y, x0 - x : x1 - x] = strip[
                    iy0 - sy0 : iy1 - sy0, x0:x1
                ]
        return out

    def read_level_full(self, level: int) -> np.ndarray:
        p = self.levels[level]
        return self.read_region_level(level, 0, 0, p["width"], p["height"])

    def read_region_centered_level0(
        self, level: int, cx0: float, cy0: float, size: int
    ):
        """
        Read a (size x size) crop at `level` centered at exact level-0 pixel (cx0, cy0).
        Returns (rgb_crop, x0_lvl, y0_lvl, scale_x, scale_y).
        """
        p = self.levels[level]
        sx = p["width"] / float(self.level0_width)
        sy = p["height"] / float(self.level0_height)
        x0_lvl = int(round(cx0 * sx - size / 2.0))
        y0_lvl = int(round(cy0 * sy - size / 2.0))
        rgb = self.read_region_level(level, x0_lvl, y0_lvl, size, size)
        return rgb, x0_lvl, y0_lvl, sx, sy


# =============================================================================
# 3. Domain-Specific Pathology Feature Engineering (H&E Deconvolution & Tissue)
# =============================================================================
# Ruifrok-Johnston canonical H&E stain absorption vectors in Optical Density space
_H_VEC = np.array([0.650, 0.704, 0.286], dtype=np.float32)
_E_VEC = np.array([0.072, 0.990, 0.105], dtype=np.float32)
_H_VEC = _H_VEC / np.linalg.norm(_H_VEC)
_E_VEC = _E_VEC / np.linalg.norm(_E_VEC)
_R_VEC = np.cross(_H_VEC, _E_VEC)
_R_VEC = _R_VEC / np.linalg.norm(_R_VEC)

HE_STAIN_MATRIX = np.stack([_H_VEC, _E_VEC, _R_VEC], axis=0).astype(
    np.float32
)  # (3, 3)
HE_STAIN_INV = np.linalg.inv(HE_STAIN_MATRIX).astype(np.float32)


def rgb_to_he_od(rgb: np.ndarray) -> np.ndarray:
    """
    Convert uint8 RGB image (..., 3) to Ruifrok-Johnston Optical Density H&E channels:
      channel 0 = Hematoxylin (nuclear chromatin density)
      channel 1 = Eosin (cytoplasm / stroma)
      channel 2 = Residual (background / ink / artifacts)
    """
    od = -np.log10(np.clip(rgb.astype(np.float32), 1.0, 255.0) / 255.0)
    return od @ HE_STAIN_INV


def he_od_to_rgb(he: np.ndarray) -> np.ndarray:
    """Invert H&E Optical Density concentrations back to uint8 RGB."""
    od = np.clip(he @ HE_STAIN_MATRIX, 0.0, 3.0)
    rgb = 255.0 * np.power(10.0, -od)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


class HEStainAugment:
    """
    Physically grounded H&E stain perturbation, HSV/gamma scanner-domain jitter,
    synchronized random resized scale/crop (0.85x-1.15x), and D4 dihedral symmetry
    designed to bridge multi-center Radboud vs. UMC Utrecht scanner/stain shift.
    """

    def __init__(
        self,
        stain_sigma_scale: float = 0.28,
        stain_sigma_shift: float = 0.10,
        brightness_jitter: float = 0.12,
        hsv_hue_jitter: float = 8.0,
        hsv_sat_jitter: float = 0.20,
        gamma_jitter: float = 0.18,
        scale_range: tuple = (0.85, 1.15),
        scale_prob: float = 0.65,
        blur_prob: float = 0.15,
        cutout_prob: float = 0.25,
    ):
        self.stain_sigma_scale = stain_sigma_scale
        self.stain_sigma_shift = stain_sigma_shift
        self.brightness_jitter = brightness_jitter
        self.hsv_hue_jitter = hsv_hue_jitter
        self.hsv_sat_jitter = hsv_sat_jitter
        self.gamma_jitter = gamma_jitter
        self.scale_range = scale_range
        self.scale_prob = scale_prob
        self.blur_prob = blur_prob
        self.cutout_prob = cutout_prob

    @staticmethod
    def _scale_crop_or_pad(
        img: np.ndarray,
        scale: float,
        interp: int,
        center_aligned: bool,
        off_y: float,
        off_x: float,
    ) -> np.ndarray:
        h, w = img.shape[:2]
        nh = max(16, int(round(h * scale)))
        nw = max(16, int(round(w * scale)))
        if nh == h and nw == w:
            return img
        resized = cv2.resize(img, (nw, nh), interpolation=interp)
        if nh >= h and nw >= w:
            max_dy = nh - h
            max_dx = nw - w
            y0 = max_dy // 2 if center_aligned else int(round(off_y * max_dy))
            x0 = max_dx // 2 if center_aligned else int(round(off_x * max_dx))
            return resized[y0 : y0 + h, x0 : x0 + w]
        pad_h = max(0, h - nh)
        pad_w = max(0, w - nw)
        top = pad_h // 2 if center_aligned else int(round(off_y * pad_h))
        left = pad_w // 2 if center_aligned else int(round(off_x * pad_w))
        bottom = pad_h - top
        right = pad_w - left
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, borderType=cv2.BORDER_REFLECT_101
        )
        return padded[:h, :w]

    def __call__(
        self, rgb: np.ndarray, mask: np.ndarray = None, ctx_rgb: np.ndarray = None
    ):
        # 1. Exact D4 dihedral group symmetry (8 orientations — pathology is rotation-invariant)
        k = random.randint(0, 3)
        if k > 0:
            rgb = np.rot90(rgb, k)
            if mask is not None:
                mask = np.rot90(mask, k)
            if ctx_rgb is not None:
                ctx_rgb = np.rot90(ctx_rgb, k)
        if random.random() < 0.5:
            rgb = np.fliplr(rgb)
            if mask is not None:
                mask = np.fliplr(mask)
            if ctx_rgb is not None:
                ctx_rgb = np.fliplr(ctx_rgb)

        # 2. Synchronized random resized scale/crop (0.85x-1.15x)
        if random.random() < self.scale_prob:
            scale = random.uniform(self.scale_range[0], self.scale_range[1])
            off_y = random.random()
            off_x = random.random()
            center_aligned = ctx_rgb is not None
            rgb = self._scale_crop_or_pad(
                rgb, scale, cv2.INTER_LINEAR, center_aligned, off_y, off_x
            )
            if mask is not None:
                mask = self._scale_crop_or_pad(
                    mask, scale, cv2.INTER_NEAREST, center_aligned, off_y, off_x
                )
            if ctx_rgb is not None:
                ctx_rgb = self._scale_crop_or_pad(
                    ctx_rgb, scale, cv2.INTER_LINEAR, True, 0.5, 0.5
                )

        # 3. Synchronized Optical-density H&E stain concentration perturbation
        if random.random() < 0.85:
            alpha = np.array(
                [
                    1.0
                    + random.uniform(-self.stain_sigma_scale, self.stain_sigma_scale),
                    1.0
                    + random.uniform(-self.stain_sigma_scale, self.stain_sigma_scale),
                    1.0 + random.uniform(-0.12, 0.12),
                ],
                dtype=np.float32,
            )
            beta = np.array(
                [
                    random.uniform(-self.stain_sigma_shift, self.stain_sigma_shift),
                    random.uniform(-self.stain_sigma_shift, self.stain_sigma_shift),
                    random.uniform(-0.04, 0.04),
                ],
                dtype=np.float32,
            )
            rgb = he_od_to_rgb(rgb_to_he_od(rgb) * alpha + beta)
            if ctx_rgb is not None:
                ctx_rgb = he_od_to_rgb(rgb_to_he_od(ctx_rgb) * alpha + beta)

        # 4. Synchronized HSV scanner-domain jitter
        if random.random() < 0.65:
            dh = random.uniform(-self.hsv_hue_jitter, self.hsv_hue_jitter)
            ds = 1.0 + random.uniform(-self.hsv_sat_jitter, self.hsv_sat_jitter)
            dv = 1.0 + random.uniform(-0.10, 0.10)

            def _apply_hsv(im: np.ndarray) -> np.ndarray:
                hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV).astype(np.float32)
                hsv[:, :, 0] = (hsv[:, :, 0] + dh) % 180.0
                hsv[:, :, 1] = np.clip(hsv[:, :, 1] * ds, 0.0, 255.0)
                hsv[:, :, 2] = np.clip(hsv[:, :, 2] * dv, 0.0, 255.0)
                return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

            rgb = _apply_hsv(rgb)
            if ctx_rgb is not None:
                ctx_rgb = _apply_hsv(ctx_rgb)

        # 5. Synchronized gamma scanner-domain jitter
        if random.random() < 0.60:
            gamma = math.exp(random.uniform(-self.gamma_jitter, self.gamma_jitter))
            lut = np.clip(
                np.round(
                    ((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0
                ),
                0,
                255,
            ).astype(np.uint8)
            rgb = cv2.LUT(rgb, lut)
            if ctx_rgb is not None:
                ctx_rgb = cv2.LUT(ctx_rgb, lut)

        # 6. Synchronized mild scanner illumination / focus jitter
        if random.random() < 0.5:
            gain = 1.0 + random.uniform(-self.brightness_jitter, self.brightness_jitter)
            bias = random.uniform(-8.0, 8.0)
            rgb = np.clip(rgb.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
            if ctx_rgb is not None:
                ctx_rgb = np.clip(
                    ctx_rgb.astype(np.float32) * gain + bias, 0, 255
                ).astype(np.uint8)

        if random.random() < self.blur_prob:
            sigma = random.uniform(0.3, 0.9)
            rgb = cv2.GaussianBlur(rgb, (3, 3), sigmaX=sigma)
            if ctx_rgb is not None:
                ctx_rgb = cv2.GaussianBlur(ctx_rgb, (3, 3), sigmaX=sigma)

        # 7. Mild tissue-artifact Cutout (p=0.25) synchronized across rgb and mask
        if random.random() < self.cutout_prob:
            h, w = rgb.shape[:2]
            ch = max(8, int(round(h * random.uniform(0.06, 0.14))))
            cw = max(8, int(round(w * random.uniform(0.06, 0.14))))
            y0 = random.randint(0, max(0, h - ch))
            x0 = random.randint(0, max(0, w - cw))
            apply_cut = True
            if mask is not None and (mask == 1).any():
                rem_pos = int((mask == 1).sum()) - int(
                    (mask[y0 : y0 + ch, x0 : x0 + cw] == 1).sum()
                )
                if rem_pos <= 0:
                    apply_cut = False
            elif mask is None:
                # Preserve central 48x48 nuclear focus on Stage-2 patches
                cy, cx = h // 2, w // 2
                if (y0 < cy + 24 and y0 + ch > cy - 24) and (
                    x0 < cx + 24 and x0 + cw > cx - 24
                ):
                    apply_cut = False
            if apply_cut:
                fill_val = random.randint(220, 250)
                rgb = rgb.copy()
                rgb[y0 : y0 + ch, x0 : x0 + cw] = fill_val
                if mask is not None:
                    mask = mask.copy()
                    sub_m = mask[y0 : y0 + ch, x0 : x0 + cw]
                    sub_m[sub_m != IGNORE_INDEX] = 0
                    mask[y0 : y0 + ch, x0 : x0 + cw] = sub_m

        rgb = np.ascontiguousarray(rgb)
        if mask is not None and ctx_rgb is not None:
            return rgb, np.ascontiguousarray(mask), np.ascontiguousarray(ctx_rgb)
        if mask is not None:
            return rgb, np.ascontiguousarray(mask)
        if ctx_rgb is not None:
            return rgb, np.ascontiguousarray(ctx_rgb)
        return rgb


def segment_tissue_and_saliency(thumb_rgb: np.ndarray):
    """
    Image-pixel-only tissue segmentation + nuclear/edge saliency map (identical for train/val/test).
    Uses HSV saturation + H&E optical density + black/pen-ink artifact rejection.
    Returns:
      tissue_mask (uint8, 0/1)
      saliency_map (uint8, 0..255) highlighting dense lymphoid / high-Hematoxylin / edge tissue
    """
    hsv = cv2.cvtColor(thumb_rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # Optical density H&E decomposition
    he = rgb_to_he_od(thumb_rgb)
    h_ch = np.clip(he[:, :, 0], 0.0, 2.0)
    e_ch = np.clip(he[:, :, 1], 0.0, 2.0)
    total_od = h_ch + e_ch

    # Reject dark scanner frame / black borders (very low V) and pure white glass (very low OD & sat)
    not_black = val > 25
    # Adaptive Otsu on saturation within non-black pixels
    sat_valid = sat[not_black]
    if sat_valid.size > 100:
        otsu_thr, _ = cv2.threshold(
            sat_valid, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        sat_thr = max(12, min(int(otsu_thr * 0.75), 35))
    else:
        sat_thr = 15

    # Tissue is present where either chromatic saturation OR H&E optical density is substantial
    # Reject greenish/cyan marker pen ink where G exceeds both R and B significantly
    r = thumb_rgb[:, :, 0].astype(np.int16)
    g = thumb_rgb[:, :, 1].astype(np.int16)
    b = thumb_rgb[:, :, 2].astype(np.int16)
    is_green_pen = (g - r > 20) & (g - b > 15)

    raw_mask = not_black & (~is_green_pen) & ((sat >= sat_thr) | (total_od >= 0.14))
    mask = raw_mask.astype(np.uint8)

    # Morphological cleanup: close small internal holes, remove tiny dust specks
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)

    # Remove tiny connected components (< 0.015% of slide pixels, min 16 px)
    num_labels, cc, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = max(16, int(0.00015 * mask.size))
    clean_mask = np.zeros_like(mask)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
            clean_mask[cc == lbl] = 1

    # Fallback if an unusually pale slide yielded empty mask
    if clean_mask.sum() < 32:
        clean_mask = (not_black & (total_od >= 0.08)).astype(np.uint8)

    # Engineered saliency map: combines Hematoxylin nuclear density + local spatial gradient
    gray = cv2.cvtColor(thumb_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)

    h_norm = (
        np.clip(h_ch / (np.percentile(h_ch[clean_mask > 0], 98) + 1e-5), 0.0, 1.0)
        if clean_mask.sum() > 10
        else h_ch
    )
    g_norm = (
        np.clip(grad / (np.percentile(grad[clean_mask > 0], 98) + 1e-5), 0.0, 1.0)
        if clean_mask.sum() > 10
        else grad
    )
    sal = (0.65 * h_norm + 0.35 * g_norm) * clean_mask
    saliency_u8 = np.clip(np.round(sal * 255.0), 0, 255).astype(np.uint8)

    return clean_mask, saliency_u8


PATCH_FEATURE_NAMES = [
    "rgb_r_mean",
    "rgb_g_mean",
    "rgb_b_mean",
    "rgb_r_std",
    "rgb_g_std",
    "rgb_b_std",
    "he_h_mean",
    "he_h_std",
    "he_h_q50",
    "he_h_q90",
    "he_h_q95",
    "he_e_mean",
    "he_e_std",
    "he_e_q50",
    "he_e_q90",
    "he_res_mean",
    "he_res_std",
    "he_ratio_mean",
    "he_ratio_q90",
    "nuc_frac_025",
    "nuc_frac_045",
    "nuc_frac_065",
    "tissue_frac",
    "hsv_sat_mean",
    "hsv_sat_std",
    "hsv_val_mean",
    "laplacian_var",
    "sobel_grad_mean",
    "sobel_grad_q90",
]
NUM_PATCH_FEATURES = len(PATCH_FEATURE_NAMES)


def extract_patch_he_features(rgb: np.ndarray) -> np.ndarray:
    """
    Extract 29 domain-engineered pathology features from an RGB patch:
    H&E optical density quantiles, nuclear area fractions, H/E ratio,
    color/saturation statistics, and morphological sharpness/gradient texture.
    """
    rgb_f = rgb.astype(np.float32) / 255.0
    he = rgb_to_he_od(rgb)
    h_ch = np.clip(he[:, :, 0], 0.0, 2.5)
    e_ch = np.clip(he[:, :, 1], 0.0, 2.5)
    r_ch = he[:, :, 2]

    tissue_mask = (h_ch + e_ch) > 0.12
    tissue_frac = float(tissue_mask.mean())

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[:, :, 1] / 255.0
    val = hsv[:, :, 2] / 255.0

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)

    he_ratio = h_ch / (e_ch + 0.08)

    feats = np.array(
        [
            rgb_f[:, :, 0].mean(),
            rgb_f[:, :, 1].mean(),
            rgb_f[:, :, 2].mean(),
            rgb_f[:, :, 0].std(),
            rgb_f[:, :, 1].std(),
            rgb_f[:, :, 2].std(),
            h_ch.mean(),
            h_ch.std(),
            np.percentile(h_ch, 50),
            np.percentile(h_ch, 90),
            np.percentile(h_ch, 95),
            e_ch.mean(),
            e_ch.std(),
            np.percentile(e_ch, 50),
            np.percentile(e_ch, 90),
            r_ch.mean(),
            r_ch.std(),
            he_ratio.mean(),
            np.percentile(he_ratio, 90),
            float((h_ch > 0.25).mean()),
            float((h_ch > 0.45).mean()),
            float((h_ch > 0.65).mean()),
            tissue_frac,
            sat.mean(),
            sat.std(),
            val.mean(),
            float(lap.var()),
            float(grad.mean()),
            float(np.percentile(grad, 90)),
        ],
        dtype=np.float32,
    )
    return feats


# =============================================================================
# 4. ASAP XML Annotation Parsing (Strictly split == 'train' ONLY!)
# =============================================================================
def parse_asap_xml_from_s3(
    annotation_uri: str, mpp_x: float, mpp_y: float, region: str = "us-west-2"
) -> dict:
    """
    Download and parse an ASAP XML annotation file from S3.
    Separates Tumor polygons from Exclusion polygons and computes level-0 bboxes & physical areas.
    """
    url = s3_uri_to_https(annotation_uri, region=region)
    raw_xml, _ = http_get_bytes(url)
    root = ET.fromstring(raw_xml)

    tumor_polys = []
    exclusion_polys = []
    lesion_stats = []
    unknown_groups = set()

    excl_names = {"exclusion", "_2", "normal", "exclude"}
    tumor_names = {"tumor", "_0", "_1", "metastases", "metastasis", "none", ""}

    for ann in root.findall(".//Annotation"):
        atype = ann.attrib.get("Type", "Polygon").lower()
        if atype not in ("polygon", "spline", "rectangle"):
            continue
        group = ann.attrib.get("PartOfGroup", "Tumor").strip().lower()
        coords_el = ann.find("Coordinates")
        if coords_el is None:
            continue

        pts_ordered = []
        for idx, c in enumerate(coords_el.findall("Coordinate")):
            order = float(c.attrib.get("Order", idx))
            x = float(c.attrib["X"])
            y = float(c.attrib["Y"])
            pts_ordered.append((order, x, y))
        if len(pts_ordered) < 3:
            continue
        pts_ordered.sort(key=lambda t: t[0])
        poly = np.array([[t[1], t[2]] for t in pts_ordered], dtype=np.float32)

        xmin, ymin = float(poly[:, 0].min()), float(poly[:, 1].min())
        xmax, ymax = float(poly[:, 0].max()), float(poly[:, 1].max())
        # Shoelace polygon area in level-0 px^2 and physical mm^2
        x_p, y_p = poly[:, 0], poly[:, 1]
        area_px2 = 0.5 * float(
            abs(np.dot(x_p, np.roll(y_p, -1)) - np.dot(y_p, np.roll(x_p, -1)))
        )
        area_um2 = area_px2 * mpp_x * mpp_y
        equiv_diam_um = 2.0 * math.sqrt(max(area_um2, 0.0) / math.pi)
        max_dim_um = max((xmax - xmin) * mpp_x, (ymax - ymin) * mpp_y)

        entry = {
            "points": poly,
            "bbox": (xmin, ymin, xmax, ymax),
            "area_px2": area_px2,
            "area_mm2": area_um2 / 1e6,
            "equiv_diam_um": equiv_diam_um,
            "max_dim_um": max_dim_um,
        }

        if group in excl_names:
            exclusion_polys.append(entry)
        else:
            if group not in tumor_names:
                unknown_groups.add(group)
            tumor_polys.append(entry)
            lesion_stats.append(
                {
                    "area_mm2": entry["area_mm2"],
                    "equiv_diam_um": entry["equiv_diam_um"],
                    "max_dim_um": entry["max_dim_um"],
                    "lesion_class": (
                        "macro"
                        if max_dim_um > 2000.0
                        else ("micro" if max_dim_um > 200.0 else "itc")
                    ),
                }
            )

    return {
        "tumor_polys": tumor_polys,
        "exclusion_polys": exclusion_polys,
        "lesion_stats": lesion_stats,
        "unknown_groups": sorted(unknown_groups),
    }


def rasterize_region_mask(
    annotation: dict,
    annotation_status: str,
    x0_lvl: int,
    y0_lvl: int,
    width: int,
    height: int,
    sx: float,
    sy: float,
    ignore_val: int = 255,
) -> np.ndarray:
    """
    Rasterize exact (Tumor - Exclusion) pixel mask for a level crop (x0_lvl, y0_lvl, width, height)
    with subpixel alignment (shift=4) back to level-0 fractional coordinates.
    For partial slides, unannotated pixels are assigned `ignore_val` (255) instead of 0.
    """
    if annotation_status == "negative" or annotation is None:
        return np.zeros((height, width), dtype=np.uint8)

    # On partial slides, unmarked tissue is NOT guaranteed normal -> initialize to ignore_val (255)
    init_val = ignore_val if annotation_status == "partial" else 0
    mask = np.full((height, width), init_val, dtype=np.uint8)

    # Region bounding box in level-0 coordinates
    rx0, ry0 = x0_lvl / sx, y0_lvl / sy
    rx1, ry1 = (x0_lvl + width) / sx, (y0_lvl + height) / sy

    for poly_entry in annotation["tumor_polys"]:
        bx0, by0, bx1, by1 = poly_entry["bbox"]
        if bx1 < rx0 or bx0 > rx1 or by1 < ry0 or by0 > ry1:
            continue
        pts = poly_entry["points"].copy()
        pts[:, 0] = pts[:, 0] * sx - x0_lvl
        pts[:, 1] = pts[:, 1] * sy - y0_lvl
        pts_fixed = np.round(pts * 16.0).astype(np.int32)
        cv2.fillPoly(mask, [pts_fixed], 1, shift=4)

    for poly_entry in annotation["exclusion_polys"]:
        bx0, by0, bx1, by1 = poly_entry["bbox"]
        if bx1 < rx0 or bx0 > rx1 or by1 < ry0 or by0 > ry1:
            continue
        pts = poly_entry["points"].copy()
        pts[:, 0] = pts[:, 0] * sx - x0_lvl
        pts[:, 1] = pts[:, 1] * sy - y0_lvl
        pts_fixed = np.round(pts * 16.0).astype(np.int32)
        cv2.fillPoly(mask, [pts_fixed], 0, shift=4)

    return mask


# =============================================================================
# 5. Parallel Metadata Extraction & Image-Only Tissue Masking (All 399 Slides)
# =============================================================================
METADATA_CACHE_PATH = WORKING_DIR / "slide_metadata.json"


def _process_single_slide_meta_and_tissue(row_dict: dict):
    slide_id = row_dict["slide_id"]
    image_uri = row_dict["image_uri"]
    mask_path = TISSUE_MASK_DIR / f"{slide_id}.npz"

    wsi = RemoteWSI(image_uri, region=DATA_CONFIG["s3_region"])
    meta = wsi.get_metadata_dict()
    meta["slide_id"] = slide_id
    meta["split"] = row_dict["split"]

    if not mask_path.exists():
        t_lvl = meta["thumb_level"]
        thumb_rgb = wsi.read_level_full(t_lvl)
        tissue_mask, saliency_u8 = segment_tissue_and_saliency(thumb_rgb)
        np.savez_compressed(
            mask_path,
            tissue_mask=tissue_mask,
            saliency=saliency_u8,
            thumb_level=np.int32(t_lvl),
            thumb_w=np.int32(thumb_rgb.shape[1]),
            thumb_h=np.int32(thumb_rgb.shape[0]),
            level0_w=np.int32(meta["level0_width"]),
            level0_h=np.int32(meta["level0_height"]),
        )
        tissue_frac = float(tissue_mask.mean())
    else:
        with np.load(mask_path) as z:
            tissue_frac = float(z["tissue_mask"].mean())

    meta["tissue_fraction"] = round(tissue_frac, 5)
    return slide_id, meta


t0 = time.time()
if METADATA_CACHE_PATH.exists():
    with open(METADATA_CACHE_PATH, "r") as f:
        slide_metadata = json.load(f)
else:
    slide_metadata = {}

missing_meta_rows = [
    row
    for row in all_slides_df.to_dict("records")
    if (row["slide_id"] not in slide_metadata)
    or (not (TISSUE_MASK_DIR / f"{row['slide_id']}.npz").exists())
]

if missing_meta_rows:
    print(
        f"[WSI Scan] Streaming headers & tissue masks for {len(missing_meta_rows)} slides from S3..."
    )
    with ThreadPoolExecutor(max_workers=DATA_CONFIG["max_workers"]) as pool:
        futures = [
            pool.submit(_process_single_slide_meta_and_tissue, r)
            for r in missing_meta_rows
        ]
        done = 0
        for fut in as_completed(futures):
            sid, meta = fut.result()
            slide_metadata[sid] = meta
            done += 1
            if done % 100 == 0 or done == len(missing_meta_rows):
                print(
                    f"  Processed {done}/{len(missing_meta_rows)} slides ({time.time() - t0:.1f}s)"
                )
    with open(METADATA_CACHE_PATH, "w") as f:
        json.dump(slide_metadata, f)
else:
    print(
        f"[WSI Scan] Loaded cached metadata & tissue masks for {len(slide_metadata)} slides."
    )


def _select_level_from_meta(
    levels: list, target_mpp: float, max_dim: int = None
) -> int:
    candidates = list(range(len(levels)))
    if max_dim is not None:
        within = [
            i
            for i in candidates
            if max(levels[i]["width"], levels[i]["height"]) <= max_dim
        ]
        if within:
            candidates = within
    best = min(
        candidates,
        key=lambda i: abs(math.log(max(levels[i]["mpp_x"], 1e-6) / target_mpp)),
    )
    return int(best)


# Dynamically recompute coarse_level & fine_level from cached levels to match current DATA_CONFIG
for _sid, _meta in slide_metadata.items():
    _levels = _meta["levels"]
    _meta["coarse_level"] = _select_level_from_meta(
        _levels, DATA_CONFIG["coarse_target_mpp"]
    )
    _meta["fine_level"] = _select_level_from_meta(
        _levels, DATA_CONFIG["fine_target_mpp"]
    )

# Pixel color & geometry self-check on one slide (ensuring valid RGB decoding, no YCbCr inversion)
_check_sid = train_df.iloc[0]["slide_id"]
_check_meta = slide_metadata[_check_sid]
_check_wsi = RemoteWSI(_check_meta["image_uri"], region=DATA_CONFIG["s3_region"])
_check_thumb = _check_wsi.read_level_full(_check_meta["thumb_level"])
_check_bg = _check_thumb[_check_thumb.mean(axis=-1) > 215]
_bg_mean = (
    _check_bg.mean(axis=0) if len(_check_bg) > 0 else _check_thumb.mean(axis=(0, 1))
)
print(
    f"[WSI Self-Check] {_check_sid}: L0=({_check_meta['level0_width']}x{_check_meta['level0_height']}), "
    f"MPP={_check_meta['mpp_x']:.4f}um, levels={_check_meta['num_levels']}, "
    f"thumb/coarse/fine={_check_meta['thumb_level']}/{_check_meta['coarse_level']}/{_check_meta['fine_level']}, "
    f"bg_RGB=({_bg_mean[0]:.0f},{_bg_mean[1]:.0f},{_bg_mean[2]:.0f})"
)
del _check_wsi, _check_thumb, _check_bg


# =============================================================================
# 6. Parse Training XML Annotations (Strictly split == 'train' ONLY!)
# =============================================================================
TRAIN_ANNOTATIONS_PATH = WORKING_DIR / "train_annotations.pkl"

if TRAIN_ANNOTATIONS_PATH.exists():
    with open(TRAIN_ANNOTATIONS_PATH, "rb") as f:
        train_annotations = pickle.load(f)
else:
    train_annotations = {}
    pos_train_rows = train_df[
        train_df["annotation_uri"].notna() & (train_df["annotation_uri"] != "")
    ].to_dict("records")
    # Strict leakage guard
    assert all(
        r["split"] == "train" for r in pos_train_rows
    ), "Non-train annotation detected!"

    def _fetch_xml(row):
        sid = row["slide_id"]
        meta = slide_metadata[sid]
        ann = parse_asap_xml_from_s3(
            row["annotation_uri"],
            meta["mpp_x"],
            meta["mpp_y"],
            DATA_CONFIG["s3_region"],
        )
        return sid, ann

    t_xml = time.time()
    with ThreadPoolExecutor(max_workers=DATA_CONFIG["max_workers"]) as pool:
        futs = [pool.submit(_fetch_xml, r) for r in pos_train_rows]
        for fut in as_completed(futs):
            sid, ann = fut.result()
            train_annotations[sid] = ann
    with open(TRAIN_ANNOTATIONS_PATH, "wb") as f:
        pickle.dump(train_annotations, f)
    print(
        f"[Train XML] Parsed {len(train_annotations)} training XML annotations in {time.time() - t_xml:.1f}s"
    )

total_lesions = sum(len(a["tumor_polys"]) for a in train_annotations.values())
total_excl = sum(len(a["exclusion_polys"]) for a in train_annotations.values())
lesion_counts = {"macro": 0, "micro": 0, "itc": 0}
for a in train_annotations.values():
    for st in a["lesion_stats"]:
        lesion_counts[st["lesion_class"]] += 1
print(
    f"[Train XML Summary] Tumor polygons={total_lesions} "
    f"(macro={lesion_counts['macro']}, micro={lesion_counts['micro']}, itc={lesion_counts['itc']}), "
    f"Exclusion polygons={total_excl}"
)


# =============================================================================
# 7. Reusable Inference Tile Grid Builder (Identical for Train/Val/Test)
# =============================================================================
def build_slide_coarse_grid(
    slide_id: str, stride: int = 448, min_tissue_frac: float = 0.03
) -> list:
    """
    Build deterministic coarse-level tile coordinates covering 100% of detected tissue
    for any slide using ONLY its cached image-derived tissue mask (no labels/XMLs).
    Returns list of dicts with level-space (x0, y0) and level-0 center (cx0, cy0).
    """
    meta = slide_metadata[slide_id]
    c_lvl = meta["coarse_level"]
    c_info = meta["levels"][c_lvl]
    cw, ch = c_info["width"], c_info["height"]
    tile_size = DATA_CONFIG["coarse_tile_size"]
    sx_c = cw / float(meta["level0_width"])
    sy_c = ch / float(meta["level0_height"])

    with np.load(TISSUE_MASK_DIR / f"{slide_id}.npz") as z:
        tmask = z["tissue_mask"]
        tw, th = int(z["thumb_w"]), int(z["thumb_h"])

    sx_t = tw / float(cw)
    sy_t = th / float(ch)

    align_to_tile = stride == tile_size
    w0 = float(meta["level0_width"])
    h0 = float(meta["level0_height"])
    tiles = []
    seen_coords = set()
    for y0 in range(0, ch, stride):
        y_start = y0 if align_to_tile else min(y0, max(0, ch - tile_size))
        for x0 in range(0, cw, stride):
            x_start = x0 if align_to_tile else min(x0, max(0, cw - tile_size))
            if (x_start, y_start) in seen_coords:
                continue
            seen_coords.add((x_start, y_start))
            # Check tissue coverage on thumbnail mask
            tx0 = max(0, int(math.floor(x_start * sx_t)))
            ty0 = max(0, int(math.floor(y_start * sy_t)))
            tx1 = min(
                tw, max(tx0 + 1, int(math.ceil(min(cw, x_start + tile_size) * sx_t)))
            )
            ty1 = min(
                th, max(ty0 + 1, int(math.ceil(min(ch, y_start + tile_size) * sy_t)))
            )
            tfrac = float(tmask[ty0:ty1, tx0:tx1].mean())
            if tfrac >= min_tissue_frac:
                tiles.append(
                    {
                        "slide_id": slide_id,
                        "coarse_level": c_lvl,
                        "x0_lvl": int(x_start),
                        "y0_lvl": int(y_start),
                        "tile_size": int(tile_size),
                        "cx0": float(
                            min(w0 - 1.0, (x_start + tile_size * 0.5) / sx_c)
                        ),
                        "cy0": float(
                            min(h0 - 1.0, (y_start + tile_size * 0.5) / sy_c)
                        ),
                        "tissue_frac": round(tfrac, 4),
                    }
                )
    return tiles


# =============================================================================
# 8. Multi-Scale Hard-Negative & Boundary-Aware Training Sampling (split=='train')
# =============================================================================
COARSE_MANIFEST_PATH = WORKING_DIR / "train_coarse_manifest_v4.csv"
FINE_MANIFEST_PATH = WORKING_DIR / "train_fine_manifest_v4.csv"
FINE_FEATURES_PATH = WORKING_DIR / "train_fine_features_v4.csv"
FEATURE_ARTIFACTS_PATH = WORKING_DIR / "feature_artifacts_v4.pkl"
HNM_COARSE_MANIFEST_PATH = WORKING_DIR / "hnm_coarse_manifest_v4.csv"
HNM_FINE_MANIFEST_PATH = WORKING_DIR / "hnm_fine_manifest_v4.csv"


def _allocate_poly_budget(polys: list, budget: int) -> np.ndarray:
    """
    Allocate positive tile/patch sampling budget across tumor polygons,
    heavily prioritizing FROC-scored macro/micro lesions (max_dim_um > 180um)
    over ignored ITCs (<= 180um).
    """
    n_polys = len(polys)
    alloc = np.zeros(n_polys, dtype=int)
    if n_polys == 0 or budget <= 0:
        return alloc

    scored_idx = [i for i, p in enumerate(polys) if p["max_dim_um"] > 180.0]
    itc_idx = [i for i, p in enumerate(polys) if p["max_dim_um"] <= 180.0]

    if len(scored_idx) > 0:
        # Reserve at least ~92% of positive budget for FROC-scored macro/micro lesions
        itc_budget = min(len(itc_idx), max(0, min(2, budget // 12))) if itc_idx else 0
        scored_budget = max(1, budget - itc_budget)

        if len(scored_idx) >= scored_budget:
            scored_sorted = sorted(
                scored_idx,
                key=lambda i: (polys[i]["max_dim_um"], polys[i]["area_mm2"]),
                reverse=True,
            )
            for i in scored_sorted[:scored_budget]:
                alloc[i] = 1
        else:
            s_weights = np.array(
                [
                    min(
                        6.0,
                        max(1.5, math.sqrt(max(polys[i]["area_mm2"], 0.005) * 25.0)),
                    )
                    for i in scored_idx
                ],
                dtype=np.float64,
            )
            raw = np.maximum(
                1, np.round(scored_budget * s_weights / s_weights.sum()).astype(int)
            )
            # Reconcile sum to exact scored_budget
            while raw.sum() > scored_budget:
                candidates = np.where(raw > 1)[0]
                if len(candidates) == 0:
                    break
                dec_i = candidates[int(np.argmax(raw[candidates]))]
                raw[dec_i] -= 1
            while raw.sum() < scored_budget:
                inc_i = int(np.argmax(s_weights / np.maximum(raw, 1)))
                raw[inc_i] += 1
            for k, orig_i in enumerate(scored_idx):
                alloc[orig_i] = int(raw[k])

        if itc_budget > 0:
            itc_sorted = sorted(
                itc_idx, key=lambda i: polys[i]["max_dim_um"], reverse=True
            )
            for i in itc_sorted[:itc_budget]:
                alloc[i] = 1
    else:
        # Fallback if a slide only contains ITC polygons
        itc_cap = min(budget, max(4, len(itc_idx) * 2))
        itc_sorted = sorted(
            itc_idx, key=lambda i: polys[i]["max_dim_um"], reverse=True
        )
        for i in itc_sorted[:itc_cap]:
            alloc[i] = 1
        rem = itc_cap - int(alloc.sum())
        for k in range(rem):
            alloc[itc_sorted[k % len(itc_sorted)]] += 1

    return alloc


def _sample_points_from_polygon(
    poly_entry: dict,
    n_points: int,
    rng: np.random.Generator,
    boundary_ratio: float = 0.55,
):
    """Sample level-0 (x, y) points strictly inside or along the boundary of a tumor polygon."""
    pts = poly_entry["points"]
    xmin, ymin, xmax, ymax = poly_entry["bbox"]
    sampled = []

    # 1. Boundary vertices (critical for crisp lesion localization & accurate centroids)
    n_bnd = max(1, int(round(n_points * boundary_ratio)))
    if len(pts) >= 3:
        idx = rng.integers(0, len(pts), size=n_bnd)
        for i in idx:
            sampled.append((float(pts[i, 0]), float(pts[i, 1]), "tumor_boundary"))

    # 2. Interior points via rejection sampling inside bounding box (fallback to centroid)
    n_int = max(0, n_points - len(sampled))
    if n_int > 0:
        cx_c, cy_c = float(pts[:, 0].mean()), float(pts[:, 1].mean())
        contour = pts.reshape(-1, 1, 2).astype(np.float32)
        found = 0
        for _ in range(n_int * 15):
            if found >= n_int:
                break
            rx = float(rng.uniform(xmin, xmax))
            ry = float(rng.uniform(ymin, ymax))
            if cv2.pointPolygonTest(contour, (rx, ry), False) >= 0:
                sampled.append((rx, ry, "tumor_interior"))
                found += 1
        while found < n_int:
            sampled.append((cx_c, cy_c, "tumor_interior"))
            found += 1
    return sampled


def _sample_normal_tissue_points(
    slide_id: str,
    n_hard: int,
    n_border: int,
    n_random: int,
    rng: np.random.Generator,
    avoid_ann: dict = None,
    near_ann: dict = None,
):
    """
    Sample diverse normal tissue level-0 coordinates using the slide's tissue & saliency maps:
      - Hard tissue: top Hematoxylin/gradient saliency (germinal centers, dense lymphoid follicles)
      - Border tissue: morphological boundary of tissue mask (prevents glass-edge false positives)
      - Random tissue: uniform tissue coverage (stroma, fat, pale parenchyma)
      - Optional near-lesion hard negatives on complete positive slides
    """
    meta = slide_metadata[slide_id]
    w0, h0 = meta["level0_width"], meta["level0_height"]
    with np.load(TISSUE_MASK_DIR / f"{slide_id}.npz") as z:
        tmask = z["tissue_mask"]
        sal = z["saliency"]
        tw, th = int(z["thumb_w"]), int(z["thumb_h"])

    sx = tw / float(w0)
    sy = th / float(h0)

    # Exclude annotated tumor pixels (dilated safely) when sampling negatives from complete positive slides
    allowed = tmask.copy()
    near_ring = np.zeros_like(tmask)
    if avoid_ann is not None and len(avoid_ann["tumor_polys"]) > 0:
        tumor_thumb = np.zeros((th, tw), dtype=np.uint8)
        for pe in avoid_ann["tumor_polys"]:
            p_sc = pe["points"].copy()
            p_sc[:, 0] *= sx
            p_sc[:, 1] *= sy
            cv2.fillPoly(tumor_thumb, [np.round(p_sc).astype(np.int32)], 1)
        # Keep safe margin outside tumor (~250um)
        safe_dil = cv2.dilate(
            tumor_thumb, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        )
        allowed[safe_dil > 0] = 0
        if near_ann is not None:
            outer_dil = cv2.dilate(
                tumor_thumb, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 37))
            )
            near_ring = ((outer_dil > 0) & (safe_dil == 0) & (allowed > 0)).astype(
                np.uint8
            )

    results = []

    def _pick_from_mask(mask_bin, count, tag, weights=None):
        ys, xs = np.nonzero(mask_bin)
        if len(xs) == 0 or count <= 0:
            return
        if weights is not None:
            w = weights[ys, xs].astype(np.float64) + 1.0
            p = w / w.sum()
            chosen = rng.choice(
                len(xs), size=min(count, len(xs)), replace=(len(xs) < count), p=p
            )
        else:
            chosen = rng.choice(
                len(xs), size=min(count, len(xs)), replace=(len(xs) < count)
            )
        for idx in chosen:
            cx0 = float((xs[idx] + rng.uniform(0.0, 1.0)) / sx)
            cy0 = float((ys[idx] + rng.uniform(0.0, 1.0)) / sy)
            results.append((cx0, cy0, tag))

    # Near-lesion hard negatives (if requested on complete positive slide)
    if near_ann is not None and near_ring.sum() > 10 and n_hard > 0:
        n_near = max(1, n_hard // 2)
        _pick_from_mask(near_ring, n_near, "hard_near_tumor", weights=sal)
        n_hard = max(0, n_hard - n_near)

    # Hard dense lymphoid tissue (top 35% saliency)
    if n_hard > 0 and allowed.sum() > 0:
        sal_vals = sal[allowed > 0]
        thr = np.percentile(sal_vals, 65) if sal_vals.size > 20 else 0
        hard_mask = (allowed > 0) & (sal >= thr)
        if hard_mask.sum() < 10:
            hard_mask = allowed > 0
        _pick_from_mask(hard_mask, n_hard, "hard_lymphoid", weights=sal)

    # Tissue border region
    if n_border > 0 and allowed.sum() > 0:
        eroded = cv2.erode(
            allowed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )
        border_mask = (allowed > 0) & (eroded == 0)
        if border_mask.sum() < 10:
            border_mask = allowed > 0
        _pick_from_mask(border_mask, n_border, "tissue_border")

    # Random uniform tissue
    if n_random > 0 and allowed.sum() > 0:
        _pick_from_mask(allowed > 0, n_random, "normal_random")

    return results


def _extract_training_samples_for_slide(row_dict: dict):
    """
    Extract both Coarse (512x512 @ ~0.95um/px, ~10x) segmentation tiles+masks
    and Fine (256x256 @ ~0.48um/px, ~20x + concentric ~10x context) refinement patches+H&E features
    for one training slide. Grouped per-slide to maximize HTTP tile cache hits.
    """
    assert (
        row_dict["split"] == "train"
    ), "Leakage guard: extraction only allowed for split=='train'!"
    slide_id = row_dict["slide_id"]
    label = int(row_dict["label"])
    ann_status = str(row_dict["annotation_status"])
    meta = slide_metadata[slide_id]
    ann = train_annotations.get(slide_id)

    rng = np.random.default_rng(abs(hash(slide_id)) % (2**32))
    wsi = RemoteWSI(
        meta["image_uri"], region=DATA_CONFIG["s3_region"], max_tile_cache=256
    )

    c_lvl = meta["coarse_level"]
    f_lvl = meta["fine_level"]
    c_size = DATA_CONFIG["coarse_tile_size"]
    f_size = DATA_CONFIG["fine_patch_size"]
    c_mpp = meta["levels"][c_lvl]["mpp_x"]
    f_mpp = meta["levels"][f_lvl]["mpp_x"]

    coarse_candidates = []
    fine_candidates = []

    if label == 1 and ann is not None and len(ann["tumor_polys"]) > 0:
        polys = ann["tumor_polys"]

        # Allocate coarse positive tile budget prioritizing FROC-scored macro/micro (>180um) over ITCs
        c_alloc = _allocate_poly_budget(polys, DATA_CONFIG["coarse_pos_per_slide"])

        for p_idx, cnt in enumerate(c_alloc):
            if cnt <= 0:
                continue
            pts = _sample_points_from_polygon(
                polys[p_idx], int(cnt), rng, boundary_ratio=0.6
            )
            for cx0, cy0, tag in pts:
                jitter_px0 = (c_size * 0.28) * meta["levels"][c_lvl]["downsample_x"]
                jx = cx0 + float(rng.uniform(-jitter_px0, jitter_px0))
                jy = cy0 + float(rng.uniform(-jitter_px0, jitter_px0))
                coarse_candidates.append((jx, jy, tag, 1))

        # Allocate fine positive patch budget prioritizing FROC-scored macro/micro (>180um) over ITCs
        f_alloc = _allocate_poly_budget(polys, DATA_CONFIG["fine_pos_per_slide"])

        for p_idx, cnt in enumerate(f_alloc):
            if cnt <= 0:
                continue
            pts = _sample_points_from_polygon(
                polys[p_idx], int(cnt), rng, boundary_ratio=0.45
            )
            for cx0, cy0, tag in pts:
                jitter_px0 = (f_size * 0.15) * meta["levels"][f_lvl]["downsample_x"]
                jx = cx0 + float(rng.uniform(-jitter_px0, jitter_px0))
                jy = cy0 + float(rng.uniform(-jitter_px0, jitter_px0))
                fine_candidates.append((jx, jy, tag, 1))

        # Hard negatives ONLY on complete positive slides (NEVER on partial slides!)
        if ann_status == "complete":
            for cx0, cy0, tag in _sample_normal_tissue_points(
                slide_id,
                n_hard=DATA_CONFIG["coarse_hard_neg_per_pos"],
                n_border=0,
                n_random=0,
                rng=rng,
                avoid_ann=ann,
                near_ann=ann,
            ):
                coarse_candidates.append((cx0, cy0, tag, 0))
            for cx0, cy0, tag in _sample_normal_tissue_points(
                slide_id,
                n_hard=DATA_CONFIG["fine_hard_neg_per_pos"],
                n_border=0,
                n_random=0,
                rng=rng,
                avoid_ann=ann,
                near_ann=ann,
            ):
                fine_candidates.append((cx0, cy0, tag, 0))
    else:
        # Normal slide (label == 0): hard dense lymphoid + border + random tissue
        n_c = DATA_CONFIG["coarse_neg_per_normal"]
        for cx0, cy0, tag in _sample_normal_tissue_points(
            slide_id,
            n_hard=max(1, int(n_c * 0.55)),
            n_border=max(1, int(n_c * 0.25)),
            n_random=max(1, n_c - int(n_c * 0.55) - int(n_c * 0.25)),
            rng=rng,
        ):
            coarse_candidates.append((cx0, cy0, tag, 0))

        n_f = DATA_CONFIG["fine_neg_per_normal"]
        for cx0, cy0, tag in _sample_normal_tissue_points(
            slide_id,
            n_hard=max(1, int(n_f * 0.60)),
            n_border=max(1, int(n_f * 0.25)),
            n_random=max(1, n_f - int(n_f * 0.60) - int(n_f * 0.25)),
            rng=rng,
        ):
            fine_candidates.append((cx0, cy0, tag, 0))

    # Extract & save Coarse tiles + dense masks
    coarse_records = []
    for idx, (cx0, cy0, tag, intended_lbl) in enumerate(coarse_candidates):
        rgb, x0_lvl, y0_lvl, sx, sy = wsi.read_region_centered_level0(
            c_lvl, cx0, cy0, c_size
        )
        mask = rasterize_region_mask(
            ann,
            ann_status,
            x0_lvl,
            y0_lvl,
            c_size,
            c_size,
            sx,
            sy,
            IGNORE_INDEX,
        )
        tumor_frac = float((mask == 1).mean())
        ignore_frac = float((mask == IGNORE_INDEX).mean())

        if intended_lbl == 1 and tumor_frac < 0.001:
            continue
        if intended_lbl == 0 and (tumor_frac > 0.0 or ignore_frac > 0.0):
            continue

        sample_id = f"{slide_id}_c{idx:03d}"
        img_path = COARSE_TILE_DIR / f"{sample_id}.jpg"
        msk_path = COARSE_TILE_DIR / f"{sample_id}_mask.png"
        Image.fromarray(rgb).save(img_path, quality=94)
        Image.fromarray(mask).save(msk_path)

        coarse_records.append(
            {
                "sample_id": sample_id,
                "slide_id": slide_id,
                "slide_label": label,
                "annotation_status": ann_status,
                "sample_tag": tag,
                "has_tumor": int(tumor_frac > 0.0),
                "tumor_frac": round(tumor_frac, 6),
                "ignore_frac": round(ignore_frac, 6),
                "coarse_level": c_lvl,
                "mpp": round(c_mpp, 5),
                "cx0": round(cx0, 1),
                "cy0": round(cy0, 1),
                "img_path": str(img_path),
                "mask_path": str(msk_path),
            }
        )

    # Extract & save Fine high-res patches + engineered H&E tabular features
    fine_records = []
    fine_feat_rows = []
    for idx, (cx0, cy0, tag, intended_lbl) in enumerate(fine_candidates):
        rgb, x0_lvl, y0_lvl, sx, sy = wsi.read_region_centered_level0(
            f_lvl, cx0, cy0, f_size
        )
        mask = rasterize_region_mask(
            ann,
            ann_status,
            x0_lvl,
            y0_lvl,
            f_size,
            f_size,
            sx,
            sy,
            IGNORE_INDEX,
        )
        tumor_frac = float((mask == 1).mean())
        ignore_frac = float((mask == IGNORE_INDEX).mean())
        center_val = int(mask[f_size // 2, f_size // 2])

        if intended_lbl == 1:
            if center_val != 1 and tumor_frac < 0.08:
                continue
            patch_label = 1
        else:
            if tumor_frac > 0.0 or ignore_frac > 0.0:
                continue
            patch_label = 0

        feats = extract_patch_he_features(rgb)
        if patch_label == 0 and feats[PATCH_FEATURE_NAMES.index("tissue_frac")] < 0.08:
            continue

        # Restore true ~5x (~486um FOV) architectural context:
        # read 512x512 at coarse_level (~0.95um/px) and downsample to 256x256 via INTER_AREA
        ctx_512, _, _, _, _ = wsi.read_region_centered_level0(
            c_lvl, cx0, cy0, f_size * 2
        )
        ctx_rgb = cv2.resize(
            ctx_512, (f_size, f_size), interpolation=cv2.INTER_AREA
        )

        sample_id = f"{slide_id}_f{idx:03d}"
        img_path = FINE_PATCH_DIR / f"{sample_id}.jpg"
        ctx_path = FINE_CTX_DIR_v4 / f"{sample_id}_ctx.jpg"
        Image.fromarray(rgb).save(img_path, quality=94)
        Image.fromarray(ctx_rgb).save(ctx_path, quality=94)

        fine_records.append(
            {
                "sample_id": sample_id,
                "slide_id": slide_id,
                "patch_label": patch_label,
                "annotation_status": ann_status,
                "sample_tag": tag,
                "tumor_frac": round(tumor_frac, 6),
                "fine_level": f_lvl,
                "mpp": round(f_mpp, 5),
                "cx0": round(cx0, 1),
                "cy0": round(cy0, 1),
                "img_path": str(img_path),
                "ctx_path": str(ctx_path),
            }
        )
        feat_dict = {
            "sample_id": sample_id,
            "slide_id": slide_id,
            "patch_label": patch_label,
        }
        for fname, fval in zip(PATCH_FEATURE_NAMES, feats):
            feat_dict[fname] = float(fval)
        fine_feat_rows.append(feat_dict)

    return coarse_records, fine_records, fine_feat_rows


if (
    COARSE_MANIFEST_PATH.exists()
    and FINE_MANIFEST_PATH.exists()
    and FINE_FEATURES_PATH.exists()
):
    train_coarse_df = pd.read_csv(COARSE_MANIFEST_PATH)
    train_fine_df = pd.read_csv(FINE_MANIFEST_PATH)
    train_fine_features_df = pd.read_csv(FINE_FEATURES_PATH)
    print(
        f"[Training Samples] Loaded cached manifests: "
        f"coarse={len(train_coarse_df)} tiles, fine={len(train_fine_df)} patches."
    )
else:
    t_ext = time.time()
    print(
        f"[Training Samples] Extracting multi-scale tiles & H&E features across {len(train_df)} train slides..."
    )
    all_coarse, all_fine, all_fine_feats = [], [], []
    train_rows = train_df.to_dict("records")

    with ThreadPoolExecutor(max_workers=DATA_CONFIG["max_workers"]) as pool:
        futs = [pool.submit(_extract_training_samples_for_slide, r) for r in train_rows]
        done = 0
        for fut in as_completed(futs):
            c_recs, f_recs, f_feats = fut.result()
            all_coarse.extend(c_recs)
            all_fine.extend(f_recs)
            all_fine_feats.extend(f_feats)
            done += 1
            if done % 54 == 0 or done == len(train_rows):
                print(
                    f"  Extracted {done}/{len(train_rows)} train slides "
                    f"(coarse={len(all_coarse)}, fine={len(all_fine)}, {time.time() - t_ext:.1f}s)"
                )

    train_coarse_df = pd.DataFrame(all_coarse)
    train_fine_df = pd.DataFrame(all_fine)
    train_fine_features_df = pd.DataFrame(all_fine_feats)

    train_coarse_df.to_csv(COARSE_MANIFEST_PATH, index=False)
    train_fine_df.to_csv(FINE_MANIFEST_PATH, index=False)
    train_fine_features_df.to_csv(FINE_FEATURES_PATH, index=False)


# =============================================================================
# 9. Fit Training-Only Scalers & H&E Normalization Stats (Zero Leakage)
# =============================================================================
train_slide_set = set(train_df["slide_id"])
assert set(train_coarse_df["slide_id"]).issubset(
    train_slide_set
), "Leakage in coarse training samples!"
assert set(train_fine_df["slide_id"]).issubset(
    train_slide_set
), "Leakage in fine training samples!"

X_fine_raw = train_fine_features_df[PATCH_FEATURE_NAMES].values.astype(np.float32)
X_fine_raw = np.nan_to_num(X_fine_raw, nan=0.0, posinf=0.0, neginf=0.0)

patch_feature_scaler = RobustScaler()
X_fine_scaled = patch_feature_scaler.fit_transform(X_fine_raw).astype(np.float32)

train_rgb_mean = [
    float(train_fine_features_df["rgb_r_mean"].mean()),
    float(train_fine_features_df["rgb_g_mean"].mean()),
    float(train_fine_features_df["rgb_b_mean"].mean()),
]
train_rgb_std = [
    float(max(train_fine_features_df["rgb_r_std"].mean(), 0.05)),
    float(max(train_fine_features_df["rgb_g_std"].mean(), 0.05)),
    float(max(train_fine_features_df["rgb_b_std"].mean(), 0.05)),
]
train_he_stats = {
    "h_mean": float(train_fine_features_df["he_h_mean"].mean()),
    "h_std": float(max(train_fine_features_df["he_h_std"].mean(), 0.05)),
    "e_mean": float(train_fine_features_df["he_e_mean"].mean()),
    "e_std": float(max(train_fine_features_df["he_e_std"].mean(), 0.05)),
}

feature_artifacts = {
    "data_config": DATA_CONFIG,
    "patch_feature_names": PATCH_FEATURE_NAMES,
    "patch_feature_scaler": patch_feature_scaler,
    "train_rgb_mean": train_rgb_mean,
    "train_rgb_std": train_rgb_std,
    "train_he_stats": train_he_stats,
    "imagenet_mean": [0.485, 0.456, 0.406],
    "imagenet_std": [0.229, 0.224, 0.225],
    "he_stain_matrix": HE_STAIN_MATRIX,
    "he_stain_inv": HE_STAIN_INV,
}
with open(FEATURE_ARTIFACTS_PATH, "wb") as f:
    pickle.dump(feature_artifacts, f)


# =============================================================================
# 10. PyTorch Multi-Scale Datasets with Domain Augmentation & H&E Channels
# =============================================================================
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def preprocess_rgb_tensor(rgb: np.ndarray) -> torch.Tensor:
    """Standardized 3-channel RGB tensor for pretrained vision backbones (identical train/val/test)."""
    x = rgb.astype(np.float32).transpose(2, 0, 1) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x)


class CoarseSegmentationDataset(Dataset):
    """
    Stage-1 coarse whole-slide segmentation dataset (512x512 @ ~1.9 um/px).
    Returns normalized RGB tensor + pixel mask (0=normal, 1=tumor, 255=ignore on partial slides)
    + sample weight (upweighting micrometastases & tumor boundaries).
    """

    def __init__(self, manifest_df: pd.DataFrame, augment: bool = True):
        self.df = manifest_df.reset_index(drop=True)
        self.augment = HEStainAugment() if augment else None

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        rgb = np.asarray(Image.open(row["img_path"]).convert("RGB"), dtype=np.uint8)
        mask = np.asarray(Image.open(row["mask_path"]), dtype=np.uint8)

        if self.augment is not None:
            rgb, mask = self.augment(rgb, mask)

        img_t = preprocess_rgb_tensor(rgb)
        mask_t = torch.from_numpy(mask.astype(np.int64))
        # Upweight tiny/boundary tumor tiles & mined hard negatives for strong FROC precision/recall
        if row["has_tumor"] == 1 and row["tumor_frac"] < 0.08:
            weight = 2.0
        elif row["sample_tag"] == "hnm_stage1_fp":
            weight = 1.50
        elif row["sample_tag"] in ("hard_near_tumor", "hard_lymphoid"):
            weight = 1.35
        else:
            weight = 1.0
        return img_t, mask_t, torch.tensor(weight, dtype=torch.float32)


class FineRefinementDataset(Dataset):
    """
    Stage-2 dual-scale refinement dataset:
      - 20x high-res nuclear crop (256x256 @ ~0.48 um/px)
      - Paired concentric 5x architectural context crop (256x256 @ ~1.9 um/px, ~490um FOV)
      - Scaled 29-dim H&E+morphology feature vector
    Returns (img_t, ctx_img_t, feat_t, label_t).
    """

    def __init__(
        self, manifest_df: pd.DataFrame, scaler: RobustScaler, augment: bool = True
    ):
        self.df = manifest_df.reset_index(drop=True)
        self.scaler = scaler
        self.augment = HEStainAugment() if augment else None

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        rgb = np.asarray(Image.open(row["img_path"]).convert("RGB"), dtype=np.uint8)
        ctx_rgb = np.asarray(Image.open(row["ctx_path"]).convert("RGB"), dtype=np.uint8)
        if self.augment is not None:
            rgb, ctx_rgb = self.augment(rgb, ctx_rgb=ctx_rgb)

        img_t = preprocess_rgb_tensor(rgb)
        ctx_img_t = preprocess_rgb_tensor(ctx_rgb)
        raw_feats = extract_patch_he_features(rgb).reshape(1, -1)
        scaled_feats = self.scaler.transform(np.nan_to_num(raw_feats, nan=0.0))[
            0
        ].astype(np.float32)
        feat_t = torch.from_numpy(scaled_feats)
        label_t = torch.tensor(float(row["patch_label"]), dtype=torch.float32)
        return img_t, ctx_img_t, feat_t, label_t


# Step-1 sanity verification
_coarse_check_ds = CoarseSegmentationDataset(train_coarse_df, augment=True)
_fine_check_ds = FineRefinementDataset(
    train_fine_df, scaler=patch_feature_scaler, augment=True
)
_c_img, _c_msk, _c_w = _coarse_check_ds[0]
_f_img, _f_ctx, _f_feat, _f_lbl = _fine_check_ds[0]
_val_sample_grid = build_slide_coarse_grid(val_inference_df.iloc[0]["slide_id"])

print(
    f"[Step 1 Complete] Coarse train tiles={len(train_coarse_df)} "
    f"(pos={int((train_coarse_df['has_tumor']==1).sum())}, neg={int((train_coarse_df['has_tumor']==0).sum())}) | "
    f"Fine train patches={len(train_fine_df)} "
    f"(pos={int((train_fine_df['patch_label']==1).sum())}, neg={int((train_fine_df['patch_label']==0).sum())}) | "
    f"Sample shapes: coarse={tuple(_c_img.shape)}/{tuple(_c_msk.shape)}, "
    f"fine={tuple(_f_img.shape)}+ctx{tuple(_f_ctx.shape)}+{tuple(_f_feat.shape)} | "
    f"Val sample '{val_inference_df.iloc[0]['slide_id']}' coarse grid={len(_val_sample_grid)} tissue tiles."
)
del (
    _coarse_check_ds,
    _fine_check_ds,
    _c_img,
    _c_msk,
    _c_w,
    _f_img,
    _f_ctx,
    _f_feat,
    _f_lbl,
    _val_sample_grid,
)


# =============================================================================
# 11. Model Design: Configuration, Building Blocks, Stage-1 & Stage-2 Models
# =============================================================================
MODEL_CONFIG = {
    # Stage-1: Cross-family coarse dense segmentation ensemble (~10x, 512x512)
    "coarse_encoder_candidates": [
        "convnext_small.fb_in22k_ft_in1k",
        "convnext_tiny.fb_in22k_ft_in1k",
        "resnet34d",
    ],
    "coarse_encoder_candidates_fold1": [
        "tf_efficientnetv2_s.in21k_ft_in1k",
        "convnext_tiny.fb_in22k_ft_in1k",
        "resnet34d",
    ],
    "coarse_fpn_dim": 128,
    "coarse_dropout": 0.20,
    "coarse_drop_path_rate": 0.25,
    "coarse_label_smoothing": 0.02,
    "coarse_encoder_lr": 6.5e-5,
    "coarse_decoder_lr": 4.5e-4,
    "coarse_weight_decay": 2.0e-2,
    "coarse_epochs": 10,
    "coarse_warmup_epochs": 2,
    "coarse_ema_decay": 0.992,
    "coarse_r2_epochs": 4,
    "coarse_r2_encoder_lr": 2.5e-5,
    "coarse_r2_decoder_lr": 1.2e-4,
    # Stage-2: Cross-family Dual-Scale multimodal refinement ensemble (~20x + true ~5x + 29 H&E feats)
    "fine_encoder_candidates": [
        "tf_efficientnetv2_s.in21k_ft_in1k",
        "densenet121",
        "resnet34d",
    ],
    "fine_ctx_encoder_candidates": [
        "convnext_tiny.fb_in22k_ft_in1k",
        "resnet34d",
    ],
    "fine_encoder_candidates_fold1": [
        "convnext_tiny.fb_in22k_ft_in1k",
        "densenet121",
        "resnet34d",
    ],
    "fine_ctx_encoder_candidates_fold1": [
        "resnet34d",
        "resnet34",
    ],
    "fine_drop_path_rate": 0.15,
    "fine_ctx_drop_path_rate": 0.20,
    "fine_tab_dim": 64,
    "fine_dropout": 0.35,
    "fine_encoder_lr": 1.5e-4,
    "fine_head_lr": 6.0e-4,
    "fine_weight_decay": 1.0e-2,
    "fine_epochs": 10,
    "fine_warmup_epochs": 2,
    "fine_ema_decay": 0.992,
}


def _create_timm_backbone(
    candidates: list, features_only: bool = False, drop_path_rate: float = 0.0
):
    """
    Load the first available pretrained ImageNet timm backbone and record its exact identity.
    When features_only=True, inspects feature_info.reduction() to dynamically select the 4
    stride-matched pyramid stages (strides 4, 8, 16, 32) or the last 4 stages for both
    4-stage (ConvNeXt) and 5-stage (EfficientNetV2/ResNet) backbones.
    """
    last_err = None
    for name in candidates:
        kwargs = {"pretrained": True}
        if features_only:
            kwargs["features_only"] = True
            try:
                probe = timm.create_model(name, pretrained=False, features_only=True)
                reds = list(probe.feature_info.reduction())
                del probe
                sel = []
                for tr in (4, 8, 16, 32):
                    matches = [i for i, r in enumerate(reds) if r == tr]
                    if matches:
                        sel.append(matches[-1])
                if len(sel) == 4 and len(set(sel)) == 4 and sel == sorted(sel):
                    kwargs["out_indices"] = tuple(sel)
                else:
                    kwargs["out_indices"] = tuple(
                        range(max(0, len(reds) - 4), len(reds))
                    )
            except Exception as exc:
                last_err = exc
                continue
        else:
            kwargs["num_classes"] = 0
            kwargs["global_pool"] = ""
        if drop_path_rate and drop_path_rate > 0.0:
            kwargs["drop_path_rate"] = float(drop_path_rate)
        try:
            net = timm.create_model(name, **kwargs)
            return net, name
        except TypeError:
            kwargs.pop("drop_path_rate", None)
            try:
                net = timm.create_model(name, **kwargs)
                return net, name
            except Exception as exc:
                last_err = exc
        except Exception as exc:
            last_err = exc
    raise RuntimeError(
        f"Failed to load any pretrained timm backbone from {candidates}: {last_err}"
    )


class GeMPool2d(nn.Module):
    """
    Generalized Mean Pooling (learnable p in [1, 6]).
    Bridges average pooling and max pooling so localized micrometastatic foci
    within a tile or high-res patch are neither drowned out nor over-sensitized to noise.
    """

    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * float(p))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.p.clamp(min=1.0, max=6.0)
        x_pos = F.relu(x).clamp(min=self.eps)
        pooled = F.adaptive_avg_pool2d(x_pos.pow(p), (1, 1)).pow(1.0 / p)
        return pooled.flatten(1)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention for emphasizing tumor-discriminative channels."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(16, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class ConvGNAct(nn.Module):
    """
    Conv2d -> GroupNorm -> SiLU block.
    GroupNorm avoids BatchNorm running-statistic drift across multi-center H&E stain domains
    and ensures exact train/inference distribution consistency during tile-by-tile WSI scanning.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        padding: int = 1,
        groups: int = 16,
    ):
        super().__init__()
        num_groups = min(groups, out_ch)
        while out_ch % num_groups != 0 and num_groups > 1:
            num_groups -= 1
        self.block = nn.Sequential(
            nn.Conv2d(
                in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False
            ),
            nn.GroupNorm(num_groups, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CoarseFPNUNet(nn.Module):
    """
    Dense spatial tumor segmentation & candidate proposal model operating at ~1.9 um/px (~5x).
    - Encoder: Pretrained ConvNeXt (7x7 depthwise kernels + LayerNorm) for broad tissue context
      and multi-center stain invariance.
    - Decoder: GroupNorm Feature Pyramid + Attention fusion producing:
        * seg_logits:  (B, 1, H, W) dense tumor probability logits for connected-component peak detection
        * aux_logits:  (B, 1, H, W) stride-8 deep supervision logits (used during training)
        * tile_logit:  (B,) GeM + Max pooled tile-level tumor presence logit (regularizes global FP rate)
    """

    def __init__(
        self,
        encoder_candidates: list,
        fpn_dim: int = 128,
        dropout: float = 0.20,
        drop_path_rate: float = 0.20,
    ):
        super().__init__()
        self.encoder, self.encoder_name = _create_timm_backbone(
            encoder_candidates, features_only=True, drop_path_rate=drop_path_rate
        )
        enc_channels = list(self.encoder.feature_info.channels())
        assert (
            len(enc_channels) == 4
        ), f"Expected 4 feature pyramid stages, got {enc_channels}"
        c1, c2, c3, c4 = enc_channels

        # Lateral 1x1 projections into unified FPN channel width
        self.lat4 = ConvGNAct(c4, fpn_dim, kernel_size=1, padding=0)
        self.lat3 = ConvGNAct(c3, fpn_dim, kernel_size=1, padding=0)
        self.lat2 = ConvGNAct(c2, fpn_dim, kernel_size=1, padding=0)
        self.lat1 = ConvGNAct(c1, fpn_dim, kernel_size=1, padding=0)

        # Top-down refinement blocks with channel attention
        self.smooth4 = nn.Sequential(ConvGNAct(fpn_dim, fpn_dim), SEBlock(fpn_dim))
        self.smooth3 = nn.Sequential(ConvGNAct(fpn_dim, fpn_dim), SEBlock(fpn_dim))
        self.smooth2 = nn.Sequential(ConvGNAct(fpn_dim, fpn_dim), SEBlock(fpn_dim))
        self.smooth1 = nn.Sequential(ConvGNAct(fpn_dim, fpn_dim), SEBlock(fpn_dim))

        # Multi-scale pyramid aggregation (concatenating p1..p4 at stride 4)
        self.fuse = nn.Sequential(
            ConvGNAct(fpn_dim * 4, fpn_dim, kernel_size=3, padding=1),
            SEBlock(fpn_dim),
            nn.Dropout2d(p=dropout),
            ConvGNAct(fpn_dim, fpn_dim // 2, kernel_size=3, padding=1),
        )

        # Dense per-pixel segmentation head
        self.seg_head = nn.Conv2d(fpn_dim // 2, 1, kernel_size=1)

        # Stride-8 deep supervision head for sharper micrometastasis boundaries
        self.aux_seg_head = nn.Sequential(
            nn.Dropout2d(p=dropout),
            nn.Conv2d(fpn_dim, 1, kernel_size=1),
        )

        # Auxiliary tile-level presence head using GeM + Max pooling on fused high-res features
        self.gem_pool = GeMPool2d(p=3.0)
        self.tile_head = nn.Sequential(
            nn.LayerNorm(fpn_dim),
            nn.Dropout(p=dropout),
            nn.Linear(fpn_dim, 1),
        )

        # Initialize segmentation bias to low prior (~4.7% -> -3.0 logit) for stable early focal training
        nn.init.constant_(self.seg_head.bias, -3.0)
        nn.init.constant_(self.aux_seg_head[-1].bias, -3.0)

    def forward(self, x: torch.Tensor) -> dict:
        in_h, in_w = x.shape[-2], x.shape[-1]
        f1, f2, f3, f4 = self.encoder(x)

        p4 = self.smooth4(self.lat4(f4))
        p3 = self.smooth3(
            self.lat3(f3)
            + F.interpolate(
                p4, size=f3.shape[-2:], mode="bilinear", align_corners=False
            )
        )
        p2 = self.smooth2(
            self.lat2(f2)
            + F.interpolate(
                p3, size=f2.shape[-2:], mode="bilinear", align_corners=False
            )
        )
        p1 = self.smooth1(
            self.lat1(f1)
            + F.interpolate(
                p2, size=f1.shape[-2:], mode="bilinear", align_corners=False
            )
        )

        # Fuse all four pyramid scales at stride-4 spatial resolution
        target_sz = p1.shape[-2:]
        p2_up = F.interpolate(p2, size=target_sz, mode="bilinear", align_corners=False)
        p3_up = F.interpolate(p3, size=target_sz, mode="bilinear", align_corners=False)
        p4_up = F.interpolate(p4, size=target_sz, mode="bilinear", align_corners=False)

        fused = self.fuse(torch.cat([p1, p2_up, p3_up, p4_up], dim=1))
        seg_s4 = self.seg_head(fused)
        seg_logits = F.interpolate(
            seg_s4, size=(in_h, in_w), mode="bilinear", align_corners=False
        )

        # Auxiliary tile presence branch (concatenates GeM + spatial max over fused features)
        g_feat = self.gem_pool(fused)
        m_feat = F.adaptive_max_pool2d(fused, (1, 1)).flatten(1)
        tile_logit = self.tile_head(torch.cat([g_feat, m_feat], dim=1)).squeeze(-1)

        out = {
            "seg_logits": seg_logits,
            "tile_logit": tile_logit,
        }
        if self.training:
            aux_s8 = self.aux_seg_head(p2)
            out["aux_logits"] = F.interpolate(
                aux_s8, size=(in_h, in_w), mode="bilinear", align_corners=False
            )
        return out


class FineMultimodalRefiner(nn.Module):
    """
    Dual-Scale High-Resolution + Architectural Context Multimodal Refinement Network.
    Combines:
      1. 20x nuclear/cellular vision backbone (EfficientNetV2-S @ ~0.48 um/px, 256x256)
         with dual GeM + Avg pooling for nuclear pleomorphism & hyperchromasia.
      2. 5x architectural context encoder (ConvNeXt-Tiny / ResNet34d @ ~1.9 um/px, 256x256, ~490um FOV)
         with dual GeM + Avg pooling to reject reactive lymphoid mimics (germinal centers, histiocytes).
      3. Residual MLP encoding Step 1's 29 Ruifrok-Johnston H&E optical-density & texture features
         with FiLM modulation of 20x nuclear embeddings.
      4. Cross-scale gated fusion so 5x architectural features both modulate and concatenate
         with the FiLM-modulated 20x nuclear and H&E embeddings.
      5. Calibration temperature buffer (`logit_temp`) for well-calibrated FROC confidence ranking.
    """

    def __init__(
        self,
        encoder_candidates: list,
        ctx_encoder_candidates: list = None,
        num_tab_features: int = NUM_PATCH_FEATURES,
        tab_dim: int = 64,
        dropout: float = 0.35,
        drop_path_rate: float = 0.15,
        ctx_drop_path_rate: float = 0.20,
    ):
        super().__init__()
        if ctx_encoder_candidates is None:
            ctx_encoder_candidates = MODEL_CONFIG["fine_ctx_encoder_candidates"]

        self.encoder, self.encoder_name = _create_timm_backbone(
            encoder_candidates, features_only=False, drop_path_rate=drop_path_rate
        )
        self.ctx_encoder, self.ctx_encoder_name = _create_timm_backbone(
            ctx_encoder_candidates,
            features_only=False,
            drop_path_rate=ctx_drop_path_rate,
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 256, 256)
            feat_map = self.encoder(dummy)
            vis_channels = feat_map.shape[1]
            ctx_map = self.ctx_encoder(dummy)
            ctx_channels = ctx_map.shape[1]

        self.vis_channels = int(vis_channels)
        self.ctx_channels = int(ctx_channels)
        self.gem_pool = GeMPool2d(p=3.0)
        self.ctx_gem_pool = GeMPool2d(p=3.0)
        self.vis_proj_dim = 256
        self.ctx_proj_dim = 192

        self.vis_proj = nn.Sequential(
            nn.Linear(self.vis_channels * 2, self.vis_proj_dim),
            nn.LayerNorm(self.vis_proj_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout),
        )

        self.ctx_proj = nn.Sequential(
            nn.Linear(self.ctx_channels * 2, self.ctx_proj_dim),
            nn.LayerNorm(self.ctx_proj_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout),
        )

        # Residual MLP for 29 domain-engineered H&E optical density & morphology features
        self.tab_in = nn.Sequential(
            nn.Linear(num_tab_features, tab_dim),
            nn.LayerNorm(tab_dim),
            nn.SiLU(inplace=True),
        )
        self.tab_res = nn.Sequential(
            nn.Dropout(p=0.15),
            nn.Linear(tab_dim, tab_dim),
            nn.LayerNorm(tab_dim),
            nn.SiLU(inplace=True),
        )

        # FiLM modulation: H&E morphology embedding modulates 20x visual channels (scale & shift)
        self.film_gamma = nn.Linear(tab_dim, self.vis_proj_dim)
        self.film_beta = nn.Linear(tab_dim, self.vis_proj_dim)
        nn.init.zeros_(self.film_gamma.weight)
        nn.init.zeros_(self.film_gamma.bias)
        nn.init.zeros_(self.film_beta.weight)
        nn.init.zeros_(self.film_beta.bias)

        # Cross-scale gated fusion: 5x architectural context modulates 20x nuclear features & is gated
        self.ctx_film_gamma = nn.Linear(self.ctx_proj_dim, self.vis_proj_dim)
        self.ctx_film_beta = nn.Linear(self.ctx_proj_dim, self.vis_proj_dim)
        nn.init.zeros_(self.ctx_film_gamma.weight)
        nn.init.zeros_(self.ctx_film_gamma.bias)
        nn.init.zeros_(self.ctx_film_beta.weight)
        nn.init.zeros_(self.ctx_film_beta.bias)

        self.ctx_gate = nn.Sequential(
            nn.Linear(self.vis_proj_dim + self.ctx_proj_dim, self.ctx_proj_dim),
            nn.Sigmoid(),
        )

        # Regularized dual-scale multimodal classifier head
        fused_dim = self.vis_proj_dim + self.ctx_proj_dim + tab_dim
        self.classifier = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Dropout(p=dropout),
            nn.Linear(fused_dim, 160),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout * 0.6),
            nn.Linear(160, 1),
        )

        # Post-hoc temperature scaling buffer (1.0 during training; calibratable on inner val)
        self.register_buffer("logit_temp", torch.tensor(1.0, dtype=torch.float32))

    def forward(
        self, img: torch.Tensor, ctx_img: torch.Tensor, tab_feats: torch.Tensor
    ) -> torch.Tensor:
        fmap = self.encoder(img)
        if fmap.ndim == 4:
            v_gem = self.gem_pool(fmap)
            v_avg = F.adaptive_avg_pool2d(fmap, (1, 1)).flatten(1)
            v_raw = torch.cat([v_gem, v_avg], dim=1)
        else:
            v_raw = torch.cat([fmap, fmap], dim=1)
        v_emb = self.vis_proj(v_raw)

        cmap = self.ctx_encoder(ctx_img)
        if cmap.ndim == 4:
            c_gem = self.ctx_gem_pool(cmap)
            c_avg = F.adaptive_avg_pool2d(cmap, (1, 1)).flatten(1)
            c_raw = torch.cat([c_gem, c_avg], dim=1)
        else:
            c_raw = torch.cat([cmap, cmap], dim=1)
        c_emb = self.ctx_proj(c_raw)

        # Clamp extreme out-of-distribution RobustScaler values for inference safety
        tab_clean = torch.clamp(tab_feats, min=-10.0, max=10.0)
        t_h = self.tab_in(tab_clean)
        t_emb = t_h + self.tab_res(t_h)

        # Gated FiLM cross-modal H&E interaction on 20x nuclear features
        gamma = 1.0 + 0.5 * torch.tanh(self.film_gamma(t_emb))
        beta = 0.5 * torch.tanh(self.film_beta(t_emb))
        v_mod = v_emb * gamma + beta

        # Cross-scale gated fusion: 5x architectural features modulate & concatenate with 20x+H&E
        c_gamma = 1.0 + 0.5 * torch.tanh(self.ctx_film_gamma(c_emb))
        c_beta = 0.5 * torch.tanh(self.ctx_film_beta(c_emb))
        v_cross = v_mod * c_gamma + c_beta
        c_gated = c_emb * self.ctx_gate(torch.cat([v_mod, c_emb], dim=1))

        fused = torch.cat([v_cross, c_gated, t_emb], dim=1)
        logit = self.classifier(fused).squeeze(-1)
        return logit

    def predict_proba(
        self, img: torch.Tensor, ctx_img: torch.Tensor, tab_feats: torch.Tensor
    ) -> torch.Tensor:
        """Calibrated tumor probability in [0, 1] for candidate confidence scoring."""
        logit = self.forward(img, ctx_img, tab_feats)
        return torch.sigmoid(logit / self.logit_temp.clamp(min=0.25, max=5.0))


# =============================================================================
# 12. Task- & FROC-Aligned Loss Functions, Optimizers, Schedulers & EMA
# =============================================================================
class CoarsePartialAwareLoss(nn.Module):
    """
    Composite segmentation + tile-presence loss aligned with CAMELYON16 FROC & partial annotations:
      1. Per-sample Masked Binary Focal Loss (strictly ignoring mask == 255 on partial slides).
      2. Batch-level weighted Masked Soft Tversky Loss (alpha_fp=0.70, beta_fn=0.30, weight=0.55)
         avoiding the per-sample singularity on pure-negative tiles.
      3. Deep supervision on stride-8 decoder logits.
      4. Partial-safe weighted auxiliary tile-presence Focal BCE loss.
      5. Sample-level weighting (upweighting micrometastases & hard negatives).
    """

    def __init__(
        self,
        ignore_index: int = IGNORE_INDEX,
        focal_gamma: float = 2.0,
        pos_weight: float = 1.0,
        tversky_alpha_fp: float = 0.70,
        tversky_beta_fn: float = 0.30,
        tversky_weight: float = 0.55,
        aux_seg_weight: float = 0.25,
        tile_loss_weight: float = 0.25,
        label_smoothing: float = 0.02,
        smooth: float = 1.0,
    ):
        super().__init__()
        self.ignore_index = ignore_index
        self.focal_gamma = focal_gamma
        self.pos_weight = pos_weight
        self.tversky_alpha_fp = tversky_alpha_fp
        self.tversky_beta_fn = tversky_beta_fn
        self.tversky_weight = tversky_weight
        self.aux_seg_weight = aux_seg_weight
        self.tile_loss_weight = tile_loss_weight
        self.label_smoothing = float(label_smoothing)
        self.smooth = smooth

    def _masked_seg_loss_per_sample(
        self, logits: torch.Tensor, mask: torch.Tensor
    ):
        logits = logits.squeeze(1)  # (B, H, W)
        valid = (mask != self.ignore_index).float()
        targets = (mask == 1).float()

        # Mild pixel label smoothing strictly on valid (mask != IGNORE_INDEX) pixels
        if self.label_smoothing > 0.0:
            smooth_targets = (
                targets * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
            ) * valid
        else:
            smooth_targets = targets * valid

        # 1. Per-sample Masked Focal BCE
        bce = F.binary_cross_entropy_with_logits(
            logits, smooth_targets, reduction="none"
        )
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1.0 - probs) * (1.0 - targets)
        focal_factor = (1.0 - pt).clamp(min=1e-6).pow(self.focal_gamma)
        class_weight = targets * self.pos_weight + (1.0 - targets) * 1.0
        focal_map = class_weight * focal_factor * bce * valid

        valid_count = valid.sum(dim=(1, 2)).clamp(min=1.0)
        has_valid = (valid.sum(dim=(1, 2)) > 0).float()
        focal_per_sample = (focal_map.sum(dim=(1, 2)) / valid_count) * has_valid

        # 2. Per-sample valid tp/fp/fn stats for batch-level weighted Soft Tversky
        p_valid = probs * valid
        t_valid = targets * valid
        tp = (p_valid * t_valid).sum(dim=(1, 2))
        fp = (p_valid * (1.0 - t_valid)).sum(dim=(1, 2))
        fn = ((1.0 - p_valid) * t_valid).sum(dim=(1, 2))

        return focal_per_sample, tp, fp, fn

    def _combine_branch_loss(
        self,
        logits: torch.Tensor,
        mask: torch.Tensor,
        w: torch.Tensor = None,
    ) -> torch.Tensor:
        focal_vec, tp, fp, fn = self._masked_seg_loss_per_sample(logits, mask)
        if w is not None:
            focal_loss = (focal_vec * w).sum() / w.sum().clamp(min=1e-6)
            tp_b = (tp * w).sum()
            fp_b = (fp * w).sum()
            fn_b = (fn * w).sum()
        else:
            focal_loss = focal_vec.mean()
            tp_b = tp.sum()
            fp_b = fp.sum()
            fn_b = fn.sum()

        # Batch-level Masked Soft Tversky (gated if batch contains zero foreground pixels)
        has_batch_pos = ((tp_b + fn_b) > 0.5).float()
        tversky_idx = (tp_b + self.smooth) / (
            tp_b
            + self.tversky_alpha_fp * fp_b
            + self.tversky_beta_fn * fn_b
            + self.smooth
        )
        tversky_loss = (1.0 - tversky_idx) * has_batch_pos
        return focal_loss + self.tversky_weight * tversky_loss

    def forward(
        self,
        outputs: dict,
        mask: torch.Tensor,
        sample_weights: torch.Tensor = None,
    ) -> torch.Tensor:
        seg_logits = outputs["seg_logits"]
        w = (
            sample_weights.to(seg_logits.device, dtype=torch.float32)
            if sample_weights is not None
            else None
        )

        main_loss = self._combine_branch_loss(seg_logits, mask, w)
        if "aux_logits" in outputs:
            aux_loss = self._combine_branch_loss(outputs["aux_logits"], mask, w)
            main_loss = main_loss + self.aux_seg_weight * aux_loss

        # Partial-annotation-safe weighted auxiliary tile-level loss
        has_pos = (mask == 1).any(dim=2).any(dim=1)
        has_ignore = (mask == self.ignore_index).any(dim=2).any(dim=1)
        tile_valid = has_pos | (~has_ignore)

        tile_loss = torch.tensor(0.0, device=main_loss.device, dtype=main_loss.dtype)
        if tile_valid.any() and "tile_logit" in outputs:
            t_logits = outputs["tile_logit"][tile_valid]
            t_targets = has_pos[tile_valid].float()
            t_bce = F.binary_cross_entropy_with_logits(
                t_logits, t_targets, reduction="none"
            )
            t_prob = torch.sigmoid(t_logits)
            t_pt = t_prob * t_targets + (1.0 - t_prob) * (1.0 - t_targets)
            t_focal = (1.0 - t_pt).clamp(min=1e-6).pow(1.5) * t_bce
            if w is not None:
                tw = w[tile_valid]
                tile_loss = (t_focal * tw).sum() / tw.sum().clamp(min=1e-6)
            else:
                tile_loss = t_focal.mean()

        return main_loss + self.tile_loss_weight * tile_loss


class FineCalibratedFocalLoss(nn.Module):
    """
    Label-smoothed asymmetric Focal BCE loss for Stage-2 candidate refinement.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        label_smoothing: float = 0.03,
        pos_weight: float = 1.0,
        neg_weight: float = 1.35,
    ):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.pos_weight = pos_weight
        self.neg_weight = neg_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        smooth_targets = (
            targets * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
        )

        bce = F.binary_cross_entropy_with_logits(
            logits, smooth_targets, reduction="none"
        )
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1.0 - probs) * (1.0 - targets)
        focal_mod = (1.0 - pt).clamp(min=1e-6).pow(self.gamma)
        class_w = targets * self.pos_weight + (1.0 - targets) * self.neg_weight
        return (class_w * focal_mod * bce).mean()


def build_param_groups_with_wd(
    model: nn.Module,
    encoder_lr: float,
    head_lr: float,
    weight_decay: float,
) -> list:
    """Split parameters into 4 groups: (encoder vs decoder/head) x (decay vs no-decay)."""
    no_decay_keywords = ("bias", "norm", "bn", "gn", "ln", "gamma", "beta", "gem_pool")
    groups = {
        ("enc", True): [],
        ("enc", False): [],
        ("head", True): [],
        ("head", False): [],
    }

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_enc = name.startswith("encoder.") or name.startswith("ctx_encoder.")
        is_no_decay = (param.ndim <= 1) or any(
            k in name.lower() for k in no_decay_keywords
        )
        key = ("enc" if is_enc else "head", not is_no_decay)
        groups[key].append(param)

    param_groups = []
    if groups[("enc", True)]:
        param_groups.append(
            {
                "params": groups[("enc", True)],
                "lr": encoder_lr,
                "weight_decay": weight_decay,
            }
        )
    if groups[("enc", False)]:
        param_groups.append(
            {"params": groups[("enc", False)], "lr": encoder_lr, "weight_decay": 0.0}
        )
    if groups[("head", True)]:
        param_groups.append(
            {
                "params": groups[("head", True)],
                "lr": head_lr,
                "weight_decay": weight_decay,
            }
        )
    if groups[("head", False)]:
        param_groups.append(
            {"params": groups[("head", False)], "lr": head_lr, "weight_decay": 0.0}
        )
    return param_groups


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.02,
) -> LambdaLR:
    """Linear warmup followed by cosine annealing down to `min_lr_ratio * base_lr`."""
    total_steps = max(1, int(total_steps))
    warmup_steps = max(0, min(int(warmup_steps), total_steps - 1))

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda=_lr_lambda)


class ModelEMA:
    """Exponential Moving Average of model weights for smoother cross-center generalization."""

    def __init__(self, model: nn.Module, decay: float = 0.992):
        self.decay = float(decay)
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


def build_coarse_components(
    device: torch.device = DEVICE,
    encoder_candidates: list = None,
):
    enc_cands = (
        encoder_candidates
        if encoder_candidates is not None
        else MODEL_CONFIG["coarse_encoder_candidates"]
    )
    model = CoarseFPNUNet(
        encoder_candidates=enc_cands,
        fpn_dim=MODEL_CONFIG["coarse_fpn_dim"],
        dropout=MODEL_CONFIG["coarse_dropout"],
        drop_path_rate=MODEL_CONFIG["coarse_drop_path_rate"],
    ).to(device)
    criterion = CoarsePartialAwareLoss(
        ignore_index=IGNORE_INDEX,
        label_smoothing=MODEL_CONFIG["coarse_label_smoothing"],
    ).to(device)
    param_groups = build_param_groups_with_wd(
        model,
        encoder_lr=MODEL_CONFIG["coarse_encoder_lr"],
        head_lr=MODEL_CONFIG["coarse_decoder_lr"],
        weight_decay=MODEL_CONFIG["coarse_weight_decay"],
    )
    optimizer = AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)
    ema = ModelEMA(model, decay=MODEL_CONFIG["coarse_ema_decay"])
    return model, criterion, optimizer, ema


def build_fine_components(
    device: torch.device = DEVICE,
    encoder_candidates: list = None,
    ctx_encoder_candidates: list = None,
):
    enc_cands = (
        encoder_candidates
        if encoder_candidates is not None
        else MODEL_CONFIG["fine_encoder_candidates"]
    )
    ctx_cands = (
        ctx_encoder_candidates
        if ctx_encoder_candidates is not None
        else MODEL_CONFIG["fine_ctx_encoder_candidates"]
    )
    model = FineMultimodalRefiner(
        encoder_candidates=enc_cands,
        ctx_encoder_candidates=ctx_cands,
        num_tab_features=NUM_PATCH_FEATURES,
        tab_dim=MODEL_CONFIG["fine_tab_dim"],
        dropout=MODEL_CONFIG["fine_dropout"],
        drop_path_rate=MODEL_CONFIG["fine_drop_path_rate"],
        ctx_drop_path_rate=MODEL_CONFIG["fine_ctx_drop_path_rate"],
    ).to(device)
    criterion = FineCalibratedFocalLoss().to(device)
    param_groups = build_param_groups_with_wd(
        model,
        encoder_lr=MODEL_CONFIG["fine_encoder_lr"],
        head_lr=MODEL_CONFIG["fine_head_lr"],
        weight_decay=MODEL_CONFIG["fine_weight_decay"],
    )
    optimizer = AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)
    ema = ModelEMA(model, decay=MODEL_CONFIG["fine_ema_decay"])
    return model, criterion, optimizer, ema


# Verify both cross-family Stage-1 and Stage-2 architectures and record MODEL_REGISTRY
STAGE1_FOLD_SPECS = [
    {"fold": 0, "encoder_candidates": MODEL_CONFIG["coarse_encoder_candidates"]},
    {"fold": 1, "encoder_candidates": MODEL_CONFIG["coarse_encoder_candidates_fold1"]},
]
STAGE2_FOLD_SPECS = [
    {
        "fold": 0,
        "encoder_candidates": MODEL_CONFIG["fine_encoder_candidates"],
        "ctx_encoder_candidates": MODEL_CONFIG["fine_ctx_encoder_candidates"],
    },
    {
        "fold": 1,
        "encoder_candidates": MODEL_CONFIG["fine_encoder_candidates_fold1"],
        "ctx_encoder_candidates": MODEL_CONFIG["fine_ctx_encoder_candidates_fold1"],
    },
]

_s1_registry_entries = []
_s2_registry_entries = []

with torch.no_grad():
    _c_x = torch.zeros(
        2,
        3,
        DATA_CONFIG["coarse_tile_size"],
        DATA_CONFIG["coarse_tile_size"],
        device=DEVICE,
    )
    _c_m = torch.zeros(
        2,
        DATA_CONFIG["coarse_tile_size"],
        DATA_CONFIG["coarse_tile_size"],
        dtype=torch.long,
        device=DEVICE,
    )
    _c_m[0, 100:140, 100:140] = 1
    _c_m[1, :, :] = IGNORE_INDEX
    _c_m[1, 50:80, 50:80] = 1  # Partial-slide simulation (tumor + ignore=255)
    _c_w = torch.tensor([2.0, 1.0], device=DEVICE)

    for _sp in STAGE1_FOLD_SPECS:
        _cm, _cc, _, _ = build_coarse_components(
            DEVICE, encoder_candidates=_sp["encoder_candidates"]
        )
        _cm.train()
        _c_out = _cm(_c_x)
        _c_loss = _cc(_c_out, _c_m, _c_w)
        assert _c_out["seg_logits"].shape == (
            2,
            1,
            DATA_CONFIG["coarse_tile_size"],
            DATA_CONFIG["coarse_tile_size"],
        )
        assert _c_out["tile_logit"].shape == (2,)
        assert torch.isfinite(_c_loss), "Non-finite Stage-1 loss!"
        _s1_registry_entries.append(
            {
                "fold": _sp["fold"],
                "architecture": "CoarseFPNUNet",
                "pretrained_backbone": f"timm/{_cm.encoder_name}",
                "drop_path_rate": MODEL_CONFIG["coarse_drop_path_rate"],
                "label_smoothing": MODEL_CONFIG["coarse_label_smoothing"],
                "pretraining_dataset": "ImageNet-22k / ImageNet-21k / ImageNet-1k (natural images)",
                "camelyon16_overlap": "None (0% overlap; general natural-image backbone only)",
                "num_params": int(sum(p.numel() for p in _cm.parameters())),
                "trainable_params": int(
                    sum(p.numel() for p in _cm.parameters() if p.requires_grad)
                ),
                "sanity_loss": round(float(_c_loss), 4),
            }
        )
        del _cm, _cc, _c_out, _c_loss

    _f_x = torch.zeros(
        2,
        3,
        DATA_CONFIG["fine_patch_size"],
        DATA_CONFIG["fine_patch_size"],
        device=DEVICE,
    )
    _f_ctx = torch.zeros(
        2,
        3,
        DATA_CONFIG["fine_patch_size"],
        DATA_CONFIG["fine_patch_size"],
        device=DEVICE,
    )
    _f_t = torch.zeros(2, NUM_PATCH_FEATURES, device=DEVICE)
    _f_y = torch.tensor([1.0, 0.0], device=DEVICE)

    for _sp in STAGE2_FOLD_SPECS:
        _fm, _fc, _, _ = build_fine_components(
            DEVICE,
            encoder_candidates=_sp["encoder_candidates"],
            ctx_encoder_candidates=_sp["ctx_encoder_candidates"],
        )
        _fm.eval()
        _f_logits = _fm(_f_x, _f_ctx, _f_t)
        _f_probs = _fm.predict_proba(_f_x, _f_ctx, _f_t)
        _f_loss = _fc(_f_logits, _f_y)
        assert _f_logits.shape == (2,) and _f_probs.shape == (2,)
        assert torch.isfinite(_f_loss), "Non-finite Stage-2 loss!"
        _s2_registry_entries.append(
            {
                "fold": _sp["fold"],
                "architecture": "FineMultimodalRefiner (Dual-Scale 20x+5x + FiLM H&E)",
                "pretrained_backbone": f"timm/{_fm.encoder_name}",
                "pretrained_ctx_backbone": f"timm/{_fm.ctx_encoder_name}",
                "pretraining_dataset": "ImageNet-22k / ImageNet-21k / ImageNet-1k (natural images)",
                "camelyon16_overlap": "None (0% overlap; general natural-image backbones only)",
                "num_tabular_features": NUM_PATCH_FEATURES,
                "num_params": int(sum(p.numel() for p in _fm.parameters())),
                "trainable_params": int(
                    sum(p.numel() for p in _fm.parameters() if p.requires_grad)
                ),
                "sanity_loss": round(float(_f_loss), 4),
            }
        )
        del _fm, _fc, _f_logits, _f_probs, _f_loss

MODEL_REGISTRY = {
    "device": str(DEVICE),
    "stage1_coarse": _s1_registry_entries[0],
    "stage1_coarse_ensemble": _s1_registry_entries,
    "stage2_fine": _s2_registry_entries[0],
    "stage2_fine_ensemble": _s2_registry_entries,
}
with open(WORKING_DIR / "model_registry.json", "w") as f:
    json.dump(MODEL_REGISTRY, f, indent=2)

print(
    f"[Step 2 Complete] Device={DEVICE} | "
    f"Stage-1 Ensemble: [{_s1_registry_entries[0]['pretrained_backbone']} ({_s1_registry_entries[0]['num_params']/1e6:.2f}M), "
    f"{_s1_registry_entries[1]['pretrained_backbone']} ({_s1_registry_entries[1]['num_params']/1e6:.2f}M)] | "
    f"Stage-2 Ensemble: [{_s2_registry_entries[0]['pretrained_backbone']}+{_s2_registry_entries[0]['pretrained_ctx_backbone']} ({_s2_registry_entries[0]['num_params']/1e6:.2f}M), "
    f"{_s2_registry_entries[1]['pretrained_backbone']}+{_s2_registry_entries[1]['pretrained_ctx_backbone']} ({_s2_registry_entries[1]['num_params']/1e6:.2f}M)]"
)
del _c_x, _c_m, _c_w, _f_x, _f_ctx, _f_t, _f_y
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()


# =============================================================================
# 13. Training Setup: AMP Helpers & Slide-Disjoint Internal Split (train-only)
# =============================================================================
# Avoid OpenCV thread oversubscription inside forked DataLoader workers
cv2.setNumThreads(0)


def _make_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except Exception:
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _amp_autocast(enabled: bool):
    if enabled:
        try:
            return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        except Exception:
            return torch.cuda.amp.autocast(enabled=True)
    return torch.amp.autocast(device_type="cpu", enabled=False)


# Build two complementary slide-disjoint 85/15 folds WITHIN split=='train'
# (disjoint internal val sets, all 20 partial slides in both train folds, 100% clean train coverage).
# The 54 official validation slides remain 100% untouched.
partial_train_slides = set(
    train_df[train_df["annotation_status"] == "partial"]["slide_id"]
)
clean_train_df = train_df[train_df["annotation_status"] != "partial"].reset_index(
    drop=True
)
strat_key = (
    clean_train_df["label"].astype(str) + "_" + clean_train_df["center_id"].astype(str)
)

sss0 = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
rem0_idx, fold0_val_idx = next(sss0.split(clean_train_df, strat_key))
fold0_val_slides = set(clean_train_df.iloc[fold0_val_idx]["slide_id"])

rem0_df = clean_train_df.iloc[rem0_idx].reset_index(drop=True)
rem0_strat_key = (
    rem0_df["label"].astype(str) + "_" + rem0_df["center_id"].astype(str)
)
sss1 = StratifiedShuffleSplit(
    n_splits=1, test_size=len(fold0_val_slides), random_state=SEED + 1
)
_, fold1_val_idx = next(sss1.split(rem0_df, rem0_strat_key))
fold1_val_slides = set(rem0_df.iloc[fold1_val_idx]["slide_id"])

all_clean_train_slides = set(clean_train_df["slide_id"])
fold0_train_slides = (all_clean_train_slides - fold0_val_slides) | partial_train_slides
fold1_train_slides = (all_clean_train_slides - fold1_val_slides) | partial_train_slides

assert fold0_val_slides.isdisjoint(fold1_val_slides), "Fold val overlap!"
assert fold0_train_slides.isdisjoint(fold0_val_slides)
assert fold1_train_slides.isdisjoint(fold1_val_slides)
assert (fold0_train_slides | fold1_train_slides) == set(
    train_df["slide_id"]
), "Clean train slides must have 100% coverage!"
assert fold0_train_slides.isdisjoint(set(val_df["slide_id"]))
assert fold1_train_slides.isdisjoint(set(val_df["slide_id"]))
assert fold0_val_slides.isdisjoint(set(val_df["slide_id"]))
assert fold1_val_slides.isdisjoint(set(val_df["slide_id"]))

FOLD_SPLITS = [
    {"fold": 0, "train_slides": fold0_train_slides, "val_slides": fold0_val_slides},
    {"fold": 1, "train_slides": fold1_train_slides, "val_slides": fold1_val_slides},
]

for _fs in FOLD_SPLITS:
    _k = _fs["fold"]
    _c_tr = int(train_coarse_df["slide_id"].isin(_fs["train_slides"]).sum())
    _c_va = int(train_coarse_df["slide_id"].isin(_fs["val_slides"]).sum())
    _f_tr = int(train_fine_df["slide_id"].isin(_fs["train_slides"]).sum())
    _f_va = int(train_fine_df["slide_id"].isin(_fs["val_slides"]).sum())
    print(
        f"[Complementary Fold {_k} (train-only)] Slides: tr={len(_fs['train_slides'])}, va={len(_fs['val_slides'])} | "
        f"Coarse tiles: {_c_tr}/{_c_va} | Fine patches: {_f_tr}/{_f_va}"
    )


# =============================================================================
# 14. Stage-1 Training Loop: 2-Fold Cross-Family CoarseFPNUNet Ensemble (R1)
# =============================================================================
COARSE_BATCH_SIZE = 8
COARSE_GRAD_ACCUM = 2  # Effective batch size = 16, VRAM-safe across all GPUs
COARSE_EPOCHS = int(MODEL_CONFIG["coarse_epochs"])
COARSE_PATIENCE = 3
NUM_DL_WORKERS = min(8, os.cpu_count() or 4)


@torch.no_grad()
def evaluate_coarse_internal(eval_model, loader, criterion):
    eval_model.eval()
    loss_sum = 0.0
    n_samples = 0
    tp_total = 0.0
    fp_total = 0.0
    fn_total = 0.0

    for imgs, masks, weights in loader:
        imgs = imgs.to(DEVICE, non_blocking=True)
        masks = masks.to(DEVICE, non_blocking=True)
        weights = weights.to(DEVICE, non_blocking=True)
        bs = imgs.size(0)

        with _amp_autocast(USE_AMP):
            outputs = eval_model(imgs)
            loss = criterion(outputs, masks, weights)

        loss_sum += float(loss.item()) * bs
        n_samples += bs

        probs = torch.sigmoid(outputs["seg_logits"].squeeze(1).float())
        valid = masks != IGNORE_INDEX
        preds = (probs >= 0.5) & valid
        targets = (masks == 1) & valid
        tp_total += float((preds & targets).sum().item())
        fp_total += float((preds & (~targets) & valid).sum().item())
        fn_total += float(((~preds) & targets).sum().item())

    avg_loss = loss_sum / max(1, n_samples)
    dice = (2.0 * tp_total + 1e-6) / (2.0 * tp_total + fp_total + fn_total + 1e-6)
    return float(avg_loss), float(dice)


s1_r1_stats = {}
t_s1_all = time.time()

for fold_idx in range(2):
    f_tr_slides = FOLD_SPLITS[fold_idx]["train_slides"]
    f_va_slides = FOLD_SPLITS[fold_idx]["val_slides"]
    f_enc_cands = STAGE1_FOLD_SPECS[fold_idx]["encoder_candidates"]

    f_tr_df = train_coarse_df[
        train_coarse_df["slide_id"].isin(f_tr_slides)
    ].reset_index(drop=True)
    f_va_df = train_coarse_df[
        train_coarse_df["slide_id"].isin(f_va_slides)
    ].reset_index(drop=True)

    c_model, c_criterion, c_optimizer, c_ema = build_coarse_components(
        DEVICE, encoder_candidates=f_enc_cands
    )
    c_tr_loader = DataLoader(
        CoarseSegmentationDataset(f_tr_df, augment=True),
        batch_size=COARSE_BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_DL_WORKERS,
        pin_memory=USE_AMP,
        drop_last=True,
        persistent_workers=(NUM_DL_WORKERS > 0),
    )
    c_va_loader = DataLoader(
        CoarseSegmentationDataset(f_va_df, augment=False),
        batch_size=COARSE_BATCH_SIZE * 2,
        shuffle=False,
        num_workers=NUM_DL_WORKERS,
        pin_memory=USE_AMP,
        drop_last=False,
        persistent_workers=(NUM_DL_WORKERS > 0),
    )

    steps_per_ep = max(1, math.ceil(len(c_tr_loader) / COARSE_GRAD_ACCUM))
    c_scheduler = build_warmup_cosine_scheduler(
        c_optimizer,
        total_steps=steps_per_ep * COARSE_EPOCHS,
        warmup_steps=steps_per_ep * int(MODEL_CONFIG["coarse_warmup_epochs"]),
        min_lr_ratio=0.02,
    )
    c_scaler = _make_grad_scaler(USE_AMP)

    print(
        f"[Stage-1 Fold {fold_idx} R1] Training {c_model.encoder_name} on {len(f_tr_df)} tiles "
        f"(val={len(f_va_df)}) for up to {COARSE_EPOCHS} epochs..."
    )
    best_va_loss = float("inf")
    best_va_dice = 0.0
    best_ep = 0
    no_imp = 0
    t_f = time.time()

    for epoch in range(1, COARSE_EPOCHS + 1):
        ep_t0 = time.time()
        c_model.train()
        c_optimizer.zero_grad(set_to_none=True)
        tr_loss_sum = 0.0
        tr_n = 0

        for step_idx, (imgs, masks, weights) in enumerate(c_tr_loader, start=1):
            imgs = imgs.to(DEVICE, non_blocking=True)
            masks = masks.to(DEVICE, non_blocking=True)
            weights = weights.to(DEVICE, non_blocking=True)
            bs = imgs.size(0)

            with _amp_autocast(USE_AMP):
                outputs = c_model(imgs)
                loss = c_criterion(outputs, masks, weights)
                loss_scaled = loss / COARSE_GRAD_ACCUM

            c_scaler.scale(loss_scaled).backward()
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs

            if (step_idx % COARSE_GRAD_ACCUM == 0) or (step_idx == len(c_tr_loader)):
                c_scaler.unscale_(c_optimizer)
                torch.nn.utils.clip_grad_norm_(c_model.parameters(), max_norm=2.0)
                prev_scale = c_scaler.get_scale() if USE_AMP else 1.0
                c_scaler.step(c_optimizer)
                c_scaler.update()
                c_optimizer.zero_grad(set_to_none=True)
                if (not USE_AMP) or (c_scaler.get_scale() >= prev_scale):
                    c_scheduler.step()
                c_ema.update(c_model)

        tr_loss = tr_loss_sum / max(1, tr_n)
        va_loss, va_dice = evaluate_coarse_internal(c_ema.ema, c_va_loader, c_criterion)
        lr_now = c_optimizer.param_groups[0]["lr"]

        improved = va_loss < best_va_loss - 1e-4
        if improved:
            best_va_loss = va_loss
            best_va_dice = va_dice
            best_ep = epoch
            no_imp = 0
            r1_ckpt = {
                "fold": fold_idx,
                "epoch": epoch,
                "encoder_name": c_model.encoder_name,
                "encoder_candidates": f_enc_cands,
                "val_loss": float(va_loss),
                "val_dice": float(va_dice),
                "state_dict": c_ema.ema.state_dict(),
            }
            torch.save(r1_ckpt, COARSE_FOLD_R1_CKPTS[fold_idx])
            torch.save(r1_ckpt, COARSE_FOLD_CKPTS[fold_idx])
            if fold_idx == 0:
                torch.save(r1_ckpt, COARSE_R1_CKPT_PATH)
                torch.save(r1_ckpt, COARSE_CKPT_PATH)
        else:
            no_imp += 1

        print(
            f"[Stage-1 F{fold_idx} R1 Ep {epoch:02d}/{COARSE_EPOCHS:02d}] "
            f"tr_loss={tr_loss:.4f} | va_loss={va_loss:.4f} | va_dice={va_dice:.4f} | "
            f"lr={lr_now:.2e} | {time.time() - ep_t0:.1f}s" + (" *" if improved else "")
        )
        if no_imp >= COARSE_PATIENCE and epoch >= 5:
            print(
                f"[Stage-1 F{fold_idx} R1 EarlyStop] Stopped at epoch {epoch}; best epoch={best_ep} "
                f"(va_loss={best_va_loss:.4f}, va_dice={best_va_dice:.4f})."
            )
            break

    s1_r1_stats[fold_idx] = {
        "val_loss": best_va_loss,
        "val_dice": best_va_dice,
        "epoch": best_ep,
        "encoder_name": c_model.encoder_name,
    }
    print(
        f"[Stage-1 F{fold_idx} R1 Done] Elapsed={time.time() - t_f:.1f}s | Best ep={best_ep} "
        f"(va_loss={best_va_loss:.4f}, va_dice={best_va_dice:.4f})"
    )
    del (
        c_tr_loader,
        c_va_loader,
        c_model,
        c_criterion,
        c_optimizer,
        c_ema,
        c_scheduler,
        c_scaler,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print(f"[Stage-1 R1 Ensemble Done] Total elapsed={time.time() - t_s1_all:.1f}s")


# =============================================================================
# 14b. Stage-1 R1-Ensemble Hard-Negative Mining (Single 18-min Pass, Filtered Per Fold)
# =============================================================================
HM_DOWNSAMPLE = 4  # 512x512 @ ~0.95 um/px -> 128x128 @ ~3.8 um/px (~Level 4 scale)
HM_SUB_SIZE = DATA_CONFIG["coarse_tile_size"] // HM_DOWNSAMPLE

HNM_CONFIG = {
    "max_wall_seconds": 12 * 60,  # Strict 12-minute wall-clock guard
    "stride": 512,  # Fast TIFF-aligned non-overlapping 10x scan
    "min_tissue_frac": 0.05,
    "coarse_batch_size": 32,
    "coarse_prefetch_chunk": 96,
    "io_workers": 36,
    "preopen_workers": 6,
    "coarse_fp_thr": 0.15,
    "fine_fp_thr": 0.12,
    "max_coarse_per_normal": 10,
    "max_coarse_per_pos": 4,
    "max_fine_per_normal": 16,
    "max_fine_per_pos": 8,
    "fine_nms_um": 250.0,
    "coarse_nms_um": 600.0,
    "tumor_dilate_um": 300.0,
}


def _open_wsi_prepared(slide_id: str, max_tile_cache: int = 2048) -> RemoteWSI:
    """Open RemoteWSI and eagerly populate coarse/fine TIFF tile offset tables."""
    meta = slide_metadata[slide_id]
    wsi = RemoteWSI(
        meta["image_uri"],
        region=DATA_CONFIG["s3_region"],
        max_tile_cache=max_tile_cache,
    )
    wsi._ensure_level_tables(int(meta["coarse_level"]))
    wsi._ensure_level_tables(int(meta["fine_level"]))
    return wsi


def _iter_slides_with_preopen(
    slide_ids: list, max_tile_cache: int = 2048, prefetch: int = 4
):
    """Yield (slide_id, preopened_wsi) while pre-opening upcoming slides in background threads."""
    with ThreadPoolExecutor(max_workers=max(1, prefetch)) as pre_pool:
        queue = []
        next_idx = 0
        while next_idx < len(slide_ids) and len(queue) < prefetch:
            sid = slide_ids[next_idx]
            queue.append((sid, pre_pool.submit(_open_wsi_prepared, sid, max_tile_cache)))
            next_idx += 1

        while queue:
            sid, fut = queue.pop(0)
            if next_idx < len(slide_ids):
                nsid = slide_ids[next_idx]
                queue.append(
                    (nsid, pre_pool.submit(_open_wsi_prepared, nsid, max_tile_cache))
                )
                next_idx += 1
            yield sid, fut


@torch.no_grad()
def mine_stage1_hard_negatives(
    eval_models,
    eligible_slide_ids: list,
    train_meta_by_sid: dict,
):
    """
    Run single fast stride-512 R1-ensemble inference pass across strictly non-partial training
    slides to harvest:
      1. Top false-positive coarse tiles (strictly outside dilated tumor masks on complete pos slides).
      2. Paired 20x + true 5x (512->256) hard-negative crops centered on Stage-1 false-positive peaks.
    Never touches partial slides or official validation/test slides; downstream folds filter strictly
    by fold_train_slides so each fold's early stopping & calibration remain leak-free.
    """
    models_list = eval_models if isinstance(eval_models, (list, tuple)) else [eval_models]
    for m in models_list:
        m.eval()

    t_hnm = time.time()
    max_sec = float(HNM_CONFIG["max_wall_seconds"])
    tile_size = int(DATA_CONFIG["coarse_tile_size"])
    fine_size = int(DATA_CONFIG["fine_patch_size"])
    tissue_frac_idx = PATCH_FEATURE_NAMES.index("tissue_frac")

    mined_coarse = []
    mined_fine = []
    slides_done = 0

    with ThreadPoolExecutor(max_workers=HNM_CONFIG["io_workers"]) as io_pool:
        for sid, wsi_fut in _iter_slides_with_preopen(
            eligible_slide_ids,
            max_tile_cache=2048,
            prefetch=HNM_CONFIG["preopen_workers"],
        ):
            if (time.time() - t_hnm) >= max_sec:
                print(
                    f"[Stage-1 HNM Guard] Reached {max_sec/60:.1f} min wall-clock limit "
                    f"after {slides_done}/{len(eligible_slide_ids)} slides."
                )
                break

            row_meta = train_meta_by_sid[sid]
            label = int(row_meta["label"])
            ann_status = str(row_meta["annotation_status"])
            assert ann_status != "partial", f"HNM leakage guard: partial slide {sid}!"
            ann = train_annotations.get(sid) if label == 1 else None

            meta = slide_metadata[sid]
            c_lvl = int(meta["coarse_level"])
            f_lvl = int(meta["fine_level"])
            c_info = meta["levels"][c_lvl]
            f_info = meta["levels"][f_lvl]
            cw, ch = int(c_info["width"]), int(c_info["height"])
            w0, h0 = int(meta["level0_width"]), int(meta["level0_height"])
            mpp_x0, mpp_y0 = float(meta["mpp_x"]), float(meta["mpp_y"])
            hm_mpp_x = float(c_info["mpp_x"]) * HM_DOWNSAMPLE
            hm_w = max(1, math.ceil(cw / HM_DOWNSAMPLE))
            hm_h = max(1, math.ceil(ch / HM_DOWNSAMPLE))

            try:
                wsi = wsi_fut.result()
            except Exception as exc:
                print(f"  [HNM Warn] Skipping {sid} due to open error: {exc}")
                continue

            tiles = build_slide_coarse_grid(
                sid,
                stride=HNM_CONFIG["stride"],
                min_tissue_frac=HNM_CONFIG["min_tissue_frac"],
            )
            if len(tiles) == 0:
                wsi._tile_cache.clear()
                slides_done += 1
                continue

            # Build dilated tumor exclusion mask at ~3.8 um/px for complete positive slides
            tumor_excl_hm = None
            if label == 1 and ann is not None and len(ann["tumor_polys"]) > 0:
                tumor_excl_hm = np.zeros((hm_h, hm_w), dtype=np.uint8)
                sx_hm = hm_w / float(w0)
                sy_hm = hm_h / float(h0)
                for pe in ann["tumor_polys"]:
                    pts = pe["points"].copy()
                    pts[:, 0] *= sx_hm
                    pts[:, 1] *= sy_hm
                    cv2.fillPoly(
                        tumor_excl_hm, [np.round(pts).astype(np.int32)], 1
                    )
                dil_px = max(
                    5, int(round(HNM_CONFIG["tumor_dilate_um"] / max(hm_mpp_x, 1e-3)))
                )
                k_sz = 2 * dil_px + 1
                tumor_excl_hm = cv2.dilate(
                    tumor_excl_hm,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz)),
                )

            def _fetch_tile(t_dict):
                rgb = wsi.read_region_level(
                    c_lvl, t_dict["x0_lvl"], t_dict["y0_lvl"], tile_size, tile_size
                )
                return t_dict, rgb, preprocess_rgb_tensor(rgb)

            chunk_sz = HNM_CONFIG["coarse_prefetch_chunk"]
            bs = HNM_CONFIG["coarse_batch_size"]
            chunks = [tiles[i : i + chunk_sz] for i in range(0, len(tiles), chunk_sz)]

            coarse_fp_cands = []
            fine_fp_cands = []

            pending = [io_pool.submit(_fetch_tile, t) for t in chunks[0]]
            for c_idx in range(len(chunks)):
                fetched = [f.result() for f in pending]
                if c_idx + 1 < len(chunks):
                    pending = [
                        io_pool.submit(_fetch_tile, t) for t in chunks[c_idx + 1]
                    ]
                else:
                    pending = []

                for b_start in range(0, len(fetched), bs):
                    batch_items = fetched[b_start : b_start + bs]
                    batch_t = torch.stack([it[2] for it in batch_items], dim=0).to(
                        DEVICE, non_blocking=True
                    )
                    with _amp_autocast(USE_AMP):
                        seg_p_sum = None
                        for m in models_list:
                            out = m(batch_t)
                            sp = torch.sigmoid(out["seg_logits"].float())
                            seg_p_sum = sp if seg_p_sum is None else (seg_p_sum + sp)
                        seg_p = seg_p_sum / float(len(models_list))
                        seg_sub = F.avg_pool2d(
                            seg_p, kernel_size=HM_DOWNSAMPLE, stride=HM_DOWNSAMPLE
                        ).squeeze(1)
                    seg_sub_np = seg_sub.cpu().numpy()

                    for k_i, (t_dict, rgb, _) in enumerate(batch_items):
                        prob_map = seg_sub_np[k_i]
                        hx0 = int(round(t_dict["x0_lvl"] / HM_DOWNSAMPLE))
                        hy0 = int(round(t_dict["y0_lvl"] / HM_DOWNSAMPLE))
                        ph = min(HM_SUB_SIZE, hm_h - hy0)
                        pw = min(HM_SUB_SIZE, hm_w - hx0)
                        if ph <= 0 or pw <= 0:
                            continue

                        sub_p = prob_map[:ph, :pw]
                        if tumor_excl_hm is not None:
                            excl_sub = tumor_excl_hm[hy0 : hy0 + ph, hx0 : hx0 + pw]
                            tile_safe = int(excl_sub.sum()) == 0
                            fp_map = np.where(excl_sub == 0, sub_p, 0.0)
                        else:
                            tile_safe = True
                            fp_map = sub_p

                        max_fp = float(fp_map.max())
                        if tile_safe and max_fp >= HNM_CONFIG["coarse_fp_thr"]:
                            coarse_fp_cands.append((max_fp, t_dict, rgb))

                        if max_fp >= HNM_CONFIG["fine_fp_thr"]:
                            flat_idx = int(np.argmax(fp_map))
                            py_rel, px_rel = divmod(flat_idx, pw)
                            cx_lvl = t_dict["x0_lvl"] + (px_rel + 0.5) * HM_DOWNSAMPLE
                            cy_lvl = t_dict["y0_lvl"] + (py_rel + 0.5) * HM_DOWNSAMPLE
                            cx0 = float(np.clip(cx_lvl * (w0 / float(cw)), 0, w0 - 1))
                            cy0 = float(np.clip(cy_lvl * (h0 / float(ch)), 0, h0 - 1))
                            fine_fp_cands.append((max_fp, cx0, cy0))

            # 1. Select & save spatially separated coarse hard-negative tiles
            max_c = (
                HNM_CONFIG["max_coarse_per_normal"]
                if label == 0
                else HNM_CONFIG["max_coarse_per_pos"]
            )
            coarse_fp_cands.sort(key=lambda x: x[0], reverse=True)
            kept_c_pts = []
            c_saved = 0
            sx_c = cw / float(w0)
            sy_c = ch / float(h0)
            c_nms_r2 = HNM_CONFIG["coarse_nms_um"] ** 2

            for score, t_dict, rgb in coarse_fp_cands:
                if c_saved >= max_c:
                    break
                cx0, cy0 = float(t_dict["cx0"]), float(t_dict["cy0"])
                if any(
                    ((cx0 - px) * mpp_x0) ** 2 + ((cy0 - py) * mpp_y0) ** 2 < c_nms_r2
                    for px, py in kept_c_pts
                ):
                    continue
                mask = rasterize_region_mask(
                    ann,
                    ann_status,
                    t_dict["x0_lvl"],
                    t_dict["y0_lvl"],
                    tile_size,
                    tile_size,
                    sx_c,
                    sy_c,
                    IGNORE_INDEX,
                )
                if float((mask == 1).mean()) > 0.0 or float(
                    (mask == IGNORE_INDEX).mean()
                ) > 0.0:
                    continue
                sample_id = f"{sid}_hnmc{c_saved:03d}"
                img_path = HNM_COARSE_DIR / f"{sample_id}.jpg"
                msk_path = HNM_COARSE_DIR / f"{sample_id}_mask.png"
                Image.fromarray(rgb).save(img_path, quality=94)
                Image.fromarray(mask).save(msk_path)
                mined_coarse.append(
                    {
                        "sample_id": sample_id,
                        "slide_id": sid,
                        "slide_label": label,
                        "annotation_status": ann_status,
                        "sample_tag": "hnm_stage1_fp",
                        "has_tumor": 0,
                        "tumor_frac": 0.0,
                        "ignore_frac": 0.0,
                        "coarse_level": c_lvl,
                        "mpp": round(float(c_info["mpp_x"]), 5),
                        "cx0": round(cx0, 1),
                        "cy0": round(cy0, 1),
                        "img_path": str(img_path),
                        "mask_path": str(msk_path),
                    }
                )
                kept_c_pts.append((cx0, cy0))
                c_saved += 1

            # 2. Select & save spatially separated paired 20x + true 5x (512->256) hard-negative crops
            max_f = (
                HNM_CONFIG["max_fine_per_normal"]
                if label == 0
                else HNM_CONFIG["max_fine_per_pos"]
            )
            fine_fp_cands.sort(key=lambda x: x[0], reverse=True)
            selected_f_pts = []
            f_nms_r2 = HNM_CONFIG["fine_nms_um"] ** 2
            for score, cx0, cy0 in fine_fp_cands:
                if any(
                    ((cx0 - px) * mpp_x0) ** 2 + ((cy0 - py) * mpp_y0) ** 2 < f_nms_r2
                    for px, py in selected_f_pts
                ):
                    continue
                selected_f_pts.append((cx0, cy0))
                if len(selected_f_pts) >= max_f + 4:
                    break

            def _fetch_hnm_fine_pair(pt):
                cx0_p, cy0_p = pt
                f_rgb, x0_f, y0_f, sx_f, sy_f = wsi.read_region_centered_level0(
                    f_lvl, cx0_p, cy0_p, fine_size
                )
                # Zero-cost S3 read from cached coarse tiles: 512x512 -> 256x256 true ~5x FOV
                ctx_512, _, _, _, _ = wsi.read_region_centered_level0(
                    c_lvl, cx0_p, cy0_p, fine_size * 2
                )
                ctx_rgb = cv2.resize(
                    ctx_512, (fine_size, fine_size), interpolation=cv2.INTER_AREA
                )
                return cx0_p, cy0_p, f_rgb, ctx_rgb, x0_f, y0_f, sx_f, sy_f

            if selected_f_pts:
                pair_futs = [
                    io_pool.submit(_fetch_hnm_fine_pair, pt) for pt in selected_f_pts
                ]
                f_saved = 0
                for pf in pair_futs:
                    if f_saved >= max_f:
                        break
                    cx0_p, cy0_p, f_rgb, ctx_rgb, x0_f, y0_f, sx_f, sy_f = pf.result()
                    f_mask = rasterize_region_mask(
                        ann,
                        ann_status,
                        x0_f,
                        y0_f,
                        fine_size,
                        fine_size,
                        sx_f,
                        sy_f,
                        IGNORE_INDEX,
                    )
                    if float((f_mask == 1).mean()) > 0.0 or float(
                        (f_mask == IGNORE_INDEX).mean()
                    ) > 0.0:
                        continue
                    feats = extract_patch_he_features(f_rgb)
                    if feats[tissue_frac_idx] < 0.08:
                        continue

                    sample_id = f"{sid}_hnmf{f_saved:03d}"
                    img_path = HNM_FINE_DIR / f"{sample_id}.jpg"
                    ctx_path = HNM_FINE_CTX_DIR / f"{sample_id}_ctx.jpg"
                    Image.fromarray(f_rgb).save(img_path, quality=94)
                    Image.fromarray(ctx_rgb).save(ctx_path, quality=94)
                    mined_fine.append(
                        {
                            "sample_id": sample_id,
                            "slide_id": sid,
                            "patch_label": 0,
                            "annotation_status": ann_status,
                            "sample_tag": "hnm_stage1_fp",
                            "tumor_frac": 0.0,
                            "fine_level": f_lvl,
                            "mpp": round(float(f_info["mpp_x"]), 5),
                            "cx0": round(cx0_p, 1),
                            "cy0": round(cy0_p, 1),
                            "img_path": str(img_path),
                            "ctx_path": str(ctx_path),
                        }
                    )
                    f_saved += 1

            wsi._tile_cache.clear()
            slides_done += 1
            if slides_done % 30 == 0 or slides_done == len(eligible_slide_ids):
                print(
                    f"  [Stage-1 R1-Ens HNM] {slides_done}/{len(eligible_slide_ids)} slides | "
                    f"coarse_fp={len(mined_coarse)}, fine_fp={len(mined_fine)} "
                    f"({time.time() - t_hnm:.1f}s)"
                )

    return pd.DataFrame(mined_coarse), pd.DataFrame(mined_fine)


# All non-partial training slides ONLY (filtered strictly per fold before R2 & Stage-2 training)
hnm_eligible_slides = sorted(all_clean_train_slides)
assert set(hnm_eligible_slides).isdisjoint(partial_train_slides)
assert set(hnm_eligible_slides).isdisjoint(set(val_df["slide_id"]))
assert set(hnm_eligible_slides).isdisjoint(set(test_df["slide_id"]))
random.Random(SEED).shuffle(hnm_eligible_slides)

train_meta_by_sid = {r["slide_id"]: r for r in train_df.to_dict("records")}

if HNM_COARSE_MANIFEST_PATH.exists() and HNM_FINE_MANIFEST_PATH.exists():
    hnm_coarse_df = pd.read_csv(HNM_COARSE_MANIFEST_PATH)
    hnm_fine_df = pd.read_csv(HNM_FINE_MANIFEST_PATH)
    if len(hnm_coarse_df) > 0:
        assert set(hnm_coarse_df["slide_id"]).issubset(set(hnm_eligible_slides))
    if len(hnm_fine_df) > 0:
        assert set(hnm_fine_df["slide_id"]).issubset(set(hnm_eligible_slides))
    print(
        f"[Stage-1 HNM] Loaded cached HNM manifests: "
        f"coarse_fp={len(hnm_coarse_df)}, fine_fp={len(hnm_fine_df)}"
    )
else:
    r1_ens_models = []
    for fold_idx in range(2):
        ck = torch.load(COARSE_FOLD_R1_CKPTS[fold_idx], map_location=DEVICE)
        m_r1 = CoarseFPNUNet(
            encoder_candidates=STAGE1_FOLD_SPECS[fold_idx]["encoder_candidates"],
            fpn_dim=MODEL_CONFIG["coarse_fpn_dim"],
            dropout=MODEL_CONFIG["coarse_dropout"],
            drop_path_rate=MODEL_CONFIG["coarse_drop_path_rate"],
        ).to(DEVICE)
        m_r1.load_state_dict(ck["state_dict"])
        m_r1.eval()
        r1_ens_models.append(m_r1)

    print(
        f"[Stage-1 R1-Ens HNM] Mining false positives across {len(hnm_eligible_slides)} "
        f"non-partial train slides with 2-model R1 ensemble (stride={HNM_CONFIG['stride']}, "
        f"guard={HNM_CONFIG['max_wall_seconds']//60} min)..."
    )
    hnm_coarse_df, hnm_fine_df = mine_stage1_hard_negatives(
        r1_ens_models, hnm_eligible_slides, train_meta_by_sid
    )
    hnm_coarse_df.to_csv(HNM_COARSE_MANIFEST_PATH, index=False)
    hnm_fine_df.to_csv(HNM_FINE_MANIFEST_PATH, index=False)
    print(
        f"[Stage-1 R1-Ens HNM Done] Harvested coarse_fp={len(hnm_coarse_df)}, "
        f"fine_fp={len(hnm_fine_df)}"
    )
    del r1_ens_models
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =============================================================================
# 14c. Stage-1 Round-2 Hard-Negative Fine-Tuning (Per Fold, Strictly Leak-Free)
# =============================================================================
COARSE_R2_EPOCHS = int(MODEL_CONFIG["coarse_r2_epochs"])

if len(hnm_coarse_df) > 0:
    for fold_idx in range(2):
        f_tr_slides = FOLD_SPLITS[fold_idx]["train_slides"]
        f_va_slides = FOLD_SPLITS[fold_idx]["val_slides"]
        f_enc_cands = STAGE1_FOLD_SPECS[fold_idx]["encoder_candidates"]

        hnm_c_fold = hnm_coarse_df[
            hnm_coarse_df["slide_id"].isin(f_tr_slides)
        ].reset_index(drop=True)
        assert set(hnm_c_fold["slide_id"]).isdisjoint(
            f_va_slides
        ), f"HNM leakage into Fold {fold_idx} val!"
        if len(hnm_c_fold) == 0:
            continue

        f_tr_base = train_coarse_df[
            train_coarse_df["slide_id"].isin(f_tr_slides)
        ].reset_index(drop=True)
        f_va_df = train_coarse_df[
            train_coarse_df["slide_id"].isin(f_va_slides)
        ].reset_index(drop=True)
        f_tr_r2_df = pd.concat([f_tr_base, hnm_c_fold], ignore_index=True)

        c_r2_loader = DataLoader(
            CoarseSegmentationDataset(f_tr_r2_df, augment=True),
            batch_size=COARSE_BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_DL_WORKERS,
            pin_memory=USE_AMP,
            drop_last=True,
            persistent_workers=(NUM_DL_WORKERS > 0),
        )
        c_va_loader = DataLoader(
            CoarseSegmentationDataset(f_va_df, augment=False),
            batch_size=COARSE_BATCH_SIZE * 2,
            shuffle=False,
            num_workers=NUM_DL_WORKERS,
            pin_memory=USE_AMP,
            drop_last=False,
            persistent_workers=(NUM_DL_WORKERS > 0),
        )

        r1_ck = torch.load(COARSE_FOLD_R1_CKPTS[fold_idx], map_location=DEVICE)
        c_r2_model = CoarseFPNUNet(
            encoder_candidates=f_enc_cands,
            fpn_dim=MODEL_CONFIG["coarse_fpn_dim"],
            dropout=MODEL_CONFIG["coarse_dropout"],
            drop_path_rate=MODEL_CONFIG["coarse_drop_path_rate"],
        ).to(DEVICE)
        c_r2_model.load_state_dict(r1_ck["state_dict"])
        for p in c_r2_model.parameters():
            p.requires_grad_(True)
        c_r2_ema = ModelEMA(c_r2_model, decay=MODEL_CONFIG["coarse_ema_decay"])
        c_r2_criterion = CoarsePartialAwareLoss(
            ignore_index=IGNORE_INDEX,
            label_smoothing=MODEL_CONFIG["coarse_label_smoothing"],
        ).to(DEVICE)

        r2_param_groups = build_param_groups_with_wd(
            c_r2_model,
            encoder_lr=MODEL_CONFIG["coarse_r2_encoder_lr"],
            head_lr=MODEL_CONFIG["coarse_r2_decoder_lr"],
            weight_decay=MODEL_CONFIG["coarse_weight_decay"],
        )
        c_r2_optimizer = AdamW(r2_param_groups, betas=(0.9, 0.999), eps=1e-8)
        r2_steps_per_ep = max(1, math.ceil(len(c_r2_loader) / COARSE_GRAD_ACCUM))
        c_r2_scheduler = build_warmup_cosine_scheduler(
            c_r2_optimizer,
            total_steps=r2_steps_per_ep * COARSE_R2_EPOCHS,
            warmup_steps=r2_steps_per_ep,
            min_lr_ratio=0.05,
        )
        c_r2_scaler = _make_grad_scaler(USE_AMP)

        print(
            f"[Stage-1 F{fold_idx} R2 HNM Fine-Tune] {c_r2_model.encoder_name} on {len(f_tr_r2_df)} tiles "
            f"(+{len(hnm_c_fold)} fold-clean HNM) for {COARSE_R2_EPOCHS} epochs..."
        )
        best_r2_loss = float("inf")
        best_r2_dice = 0.0
        best_r2_ep = 0
        t_r2 = time.time()

        for epoch in range(1, COARSE_R2_EPOCHS + 1):
            ep_t0 = time.time()
            c_r2_model.train()
            c_r2_optimizer.zero_grad(set_to_none=True)
            tr_loss_sum = 0.0
            tr_n = 0

            for step_idx, (imgs, masks, weights) in enumerate(c_r2_loader, start=1):
                imgs = imgs.to(DEVICE, non_blocking=True)
                masks = masks.to(DEVICE, non_blocking=True)
                weights = weights.to(DEVICE, non_blocking=True)
                bs = imgs.size(0)

                with _amp_autocast(USE_AMP):
                    outputs = c_r2_model(imgs)
                    loss = c_r2_criterion(outputs, masks, weights)
                    loss_scaled = loss / COARSE_GRAD_ACCUM

                c_r2_scaler.scale(loss_scaled).backward()
                tr_loss_sum += float(loss.item()) * bs
                tr_n += bs

                if (step_idx % COARSE_GRAD_ACCUM == 0) or (
                    step_idx == len(c_r2_loader)
                ):
                    c_r2_scaler.unscale_(c_r2_optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        c_r2_model.parameters(), max_norm=2.0
                    )
                    prev_scale = c_r2_scaler.get_scale() if USE_AMP else 1.0
                    c_r2_scaler.step(c_r2_optimizer)
                    c_r2_scaler.update()
                    c_r2_optimizer.zero_grad(set_to_none=True)
                    if (not USE_AMP) or (c_r2_scaler.get_scale() >= prev_scale):
                        c_r2_scheduler.step()
                    c_r2_ema.update(c_r2_model)

            tr_loss = tr_loss_sum / max(1, tr_n)
            va_loss, va_dice = evaluate_coarse_internal(
                c_r2_ema.ema, c_va_loader, c_r2_criterion
            )
            lr_now = c_r2_optimizer.param_groups[0]["lr"]

            improved = va_loss < best_r2_loss - 1e-4
            if improved:
                best_r2_loss = va_loss
                best_r2_dice = va_dice
                best_r2_ep = epoch
                torch.save(
                    {
                        "fold": fold_idx,
                        "epoch": epoch,
                        "round": 2,
                        "encoder_name": c_r2_model.encoder_name,
                        "encoder_candidates": f_enc_cands,
                        "val_loss": float(va_loss),
                        "val_dice": float(va_dice),
                        "state_dict": c_r2_ema.ema.state_dict(),
                    },
                    COARSE_FOLD_R2_CKPTS[fold_idx],
                )

            print(
                f"[Stage-1 F{fold_idx} R2 Ep {epoch:02d}/{COARSE_R2_EPOCHS:02d}] "
                f"tr_loss={tr_loss:.4f} | va_loss={va_loss:.4f} | va_dice={va_dice:.4f} | "
                f"lr={lr_now:.2e} | {time.time() - ep_t0:.1f}s"
                + (" *" if improved else "")
            )

        r1_loss = s1_r1_stats[fold_idx]["val_loss"]
        r1_dice = s1_r1_stats[fold_idx]["val_dice"]
        if COARSE_FOLD_R2_CKPTS[fold_idx].exists() and (
            best_r2_loss <= r1_loss + 0.08 and best_r2_dice >= r1_dice - 0.05
        ):
            r2_best = torch.load(COARSE_FOLD_R2_CKPTS[fold_idx], map_location=DEVICE)
            torch.save(r2_best, COARSE_FOLD_CKPTS[fold_idx])
            if fold_idx == 0:
                torch.save(r2_best, COARSE_R2_CKPT_PATH)
                torch.save(r2_best, COARSE_CKPT_PATH)
            print(
                f"[Stage-1 F{fold_idx} R2 Selected] Elapsed={time.time() - t_r2:.1f}s | "
                f"Promoted R2 ep={best_r2_ep} (va_loss={best_r2_loss:.4f}, va_dice={best_r2_dice:.4f}) "
                f"over R1 (va_loss={r1_loss:.4f}, va_dice={r1_dice:.4f})."
            )
        else:
            print(
                f"[Stage-1 F{fold_idx} R2 Fallback] Kept R1 checkpoint "
                f"(R2 va_loss={best_r2_loss:.4f}, va_dice={best_r2_dice:.4f} "
                f"vs R1 va_loss={r1_loss:.4f}, va_dice={r1_dice:.4f})."
            )

        del (
            c_r2_loader,
            c_va_loader,
            c_r2_model,
            c_r2_ema,
            c_r2_criterion,
            c_r2_optimizer,
            c_r2_scheduler,
            c_r2_scaler,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# =============================================================================
# 15. Stage-2 Training Loop: 2-Fold Cross-Family Dual-Scale Multimodal Ensemble
# =============================================================================
FINE_BATCH_SIZE = 48
FINE_EPOCHS = int(MODEL_CONFIG["fine_epochs"])
FINE_PATIENCE = 3


@torch.no_grad()
def evaluate_fine_internal(eval_model, loader, criterion):
    eval_model.eval()
    loss_sum = 0.0
    n_samples = 0
    all_logits = []
    all_labels = []

    for imgs, ctx_imgs, feats, labels in loader:
        imgs = imgs.to(DEVICE, non_blocking=True)
        ctx_imgs = ctx_imgs.to(DEVICE, non_blocking=True)
        feats = feats.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)
        bs = imgs.size(0)

        with _amp_autocast(USE_AMP):
            logits = eval_model(imgs, ctx_imgs, feats)
            loss = criterion(logits, labels)

        loss_sum += float(loss.item()) * bs
        n_samples += bs
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(labels.float().cpu().numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    probs_np = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -30.0, 30.0)))

    avg_loss = float(loss_sum / max(1, n_samples))
    if len(np.unique(labels_np)) > 1:
        auroc = float(roc_auc_score(labels_np, probs_np))
        ap = float(average_precision_score(labels_np, probs_np))
    else:
        auroc, ap = 0.5, 0.5
    return avg_loss, auroc, ap, logits_np, labels_np


t_s2_all = time.time()
for fold_idx in range(2):
    f_tr_slides = FOLD_SPLITS[fold_idx]["train_slides"]
    f_va_slides = FOLD_SPLITS[fold_idx]["val_slides"]
    f_enc_cands = STAGE2_FOLD_SPECS[fold_idx]["encoder_candidates"]
    f_ctx_cands = STAGE2_FOLD_SPECS[fold_idx]["ctx_encoder_candidates"]

    f_tr_base = train_fine_df[
        train_fine_df["slide_id"].isin(f_tr_slides)
    ].reset_index(drop=True)
    f_va_df = train_fine_df[
        train_fine_df["slide_id"].isin(f_va_slides)
    ].reset_index(drop=True)

    if len(hnm_fine_df) > 0:
        hnm_f_fold = hnm_fine_df[
            hnm_fine_df["slide_id"].isin(f_tr_slides)
        ].reset_index(drop=True)
        assert set(hnm_f_fold["slide_id"]).isdisjoint(
            f_va_slides
        ), f"Stage-2 HNM leakage into Fold {fold_idx} val!"
        f_tr_aug_df = pd.concat([f_tr_base, hnm_f_fold], ignore_index=True)
    else:
        hnm_f_fold = pd.DataFrame()
        f_tr_aug_df = f_tr_base.copy()

    f_model, f_criterion, f_optimizer, f_ema = build_fine_components(
        DEVICE,
        encoder_candidates=f_enc_cands,
        ctx_encoder_candidates=f_ctx_cands,
    )

    print(
        f"[Stage-2 F{fold_idx} Dataset] tr={len(f_tr_aug_df)} "
        f"(pos={int((f_tr_aug_df['patch_label']==1).sum())}, "
        f"neg={int((f_tr_aug_df['patch_label']==0).sum())}, incl. {len(hnm_f_fold)} fold-clean HNM) | "
        f"va={len(f_va_df)}"
    )

    f_tr_loader = DataLoader(
        FineRefinementDataset(f_tr_aug_df, scaler=patch_feature_scaler, augment=True),
        batch_size=FINE_BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_DL_WORKERS,
        pin_memory=USE_AMP,
        drop_last=True,
        persistent_workers=(NUM_DL_WORKERS > 0),
    )
    f_va_loader = DataLoader(
        FineRefinementDataset(f_va_df, scaler=patch_feature_scaler, augment=False),
        batch_size=FINE_BATCH_SIZE * 2,
        shuffle=False,
        num_workers=NUM_DL_WORKERS,
        pin_memory=USE_AMP,
        drop_last=False,
        persistent_workers=(NUM_DL_WORKERS > 0),
    )

    f_scheduler = build_warmup_cosine_scheduler(
        f_optimizer,
        total_steps=max(1, len(f_tr_loader)) * FINE_EPOCHS,
        warmup_steps=max(1, len(f_tr_loader)) * int(MODEL_CONFIG["fine_warmup_epochs"]),
        min_lr_ratio=0.02,
    )
    f_scaler = _make_grad_scaler(USE_AMP)

    print(
        f"[Stage-2 F{fold_idx} Dual-Scale] Training {f_model.encoder_name} (20x) + "
        f"{f_model.ctx_encoder_name} (5x) + 29 H&E features for up to {FINE_EPOCHS} epochs..."
    )
    best_score = float("-inf")
    best_va_auroc = 0.0
    best_va_ap = 0.0
    best_ep = 0
    no_imp = 0
    t_f2 = time.time()

    for epoch in range(1, FINE_EPOCHS + 1):
        ep_t0 = time.time()
        f_model.train()
        tr_loss_sum = 0.0
        tr_n = 0

        for imgs, ctx_imgs, feats, labels in f_tr_loader:
            imgs = imgs.to(DEVICE, non_blocking=True)
            ctx_imgs = ctx_imgs.to(DEVICE, non_blocking=True)
            feats = feats.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            bs = imgs.size(0)

            f_optimizer.zero_grad(set_to_none=True)
            with _amp_autocast(USE_AMP):
                logits = f_model(imgs, ctx_imgs, feats)
                loss = f_criterion(logits, labels)

            f_scaler.scale(loss).backward()
            f_scaler.unscale_(f_optimizer)
            torch.nn.utils.clip_grad_norm_(f_model.parameters(), max_norm=2.0)
            prev_scale = f_scaler.get_scale() if USE_AMP else 1.0
            f_scaler.step(f_optimizer)
            f_scaler.update()
            if (not USE_AMP) or (f_scaler.get_scale() >= prev_scale):
                f_scheduler.step()
            f_ema.update(f_model)

            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs

        tr_loss = tr_loss_sum / max(1, tr_n)
        va_loss, va_auroc, va_ap, _, _ = evaluate_fine_internal(
            f_ema.ema, f_va_loader, f_criterion
        )
        lr_now = f_optimizer.param_groups[0]["lr"]

        sel_score = 0.5 * va_ap + 0.5 * va_auroc - 0.15 * va_loss
        improved = sel_score > best_score + 1e-4
        if improved:
            best_score = sel_score
            best_va_auroc = va_auroc
            best_va_ap = va_ap
            best_ep = epoch
            no_imp = 0
            torch.save(
                {
                    "fold": fold_idx,
                    "epoch": epoch,
                    "encoder_name": f_model.encoder_name,
                    "ctx_encoder_name": f_model.ctx_encoder_name,
                    "encoder_candidates": f_enc_cands,
                    "ctx_encoder_candidates": f_ctx_cands,
                    "val_loss": float(va_loss),
                    "val_auroc": float(va_auroc),
                    "val_ap": float(va_ap),
                    "state_dict": f_ema.ema.state_dict(),
                },
                FINE_FOLD_CKPTS[fold_idx],
            )
        else:
            no_imp += 1

        print(
            f"[Stage-2 F{fold_idx} Ep {epoch:02d}/{FINE_EPOCHS:02d}] "
            f"tr_loss={tr_loss:.4f} | va_loss={va_loss:.4f} | va_auroc={va_auroc:.4f} | "
            f"va_ap={va_ap:.4f} | lr={lr_now:.2e} | {time.time() - ep_t0:.1f}s"
            + (" *" if improved else "")
        )
        if no_imp >= FINE_PATIENCE and epoch >= 5:
            print(
                f"[Stage-2 F{fold_idx} EarlyStop] Stopped at epoch {epoch}; best ep={best_ep} "
                f"(va_auroc={best_va_auroc:.4f}, va_ap={best_va_ap:.4f})."
            )
            break

    # Leak-free post-hoc temperature calibration on fold's own internal validation logits
    best_f_ck = torch.load(FINE_FOLD_CKPTS[fold_idx], map_location=DEVICE)
    f_ema.ema.load_state_dict(best_f_ck["state_dict"])
    f_ema.ema.eval()

    _, _, _, va_logits_best, va_labels_best = evaluate_fine_internal(
        f_ema.ema, f_va_loader, f_criterion
    )

    def _nll_for_temp(temp_val: float) -> float:
        scaled = np.clip(va_logits_best / temp_val, -30.0, 30.0)
        nll = (
            np.maximum(scaled, 0.0)
            - scaled * va_labels_best
            + np.log1p(np.exp(-np.abs(scaled)))
        )
        return float(nll.mean())

    opt_res = minimize_scalar(_nll_for_temp, bounds=(0.5, 3.0), method="bounded")
    cal_temp = float(np.clip(opt_res.x, 0.5, 3.0))
    f_ema.ema.logit_temp.fill_(cal_temp)
    best_f_ck["state_dict"] = f_ema.ema.state_dict()
    best_f_ck["logit_temp"] = cal_temp
    torch.save(best_f_ck, FINE_FOLD_CKPTS[fold_idx])
    if fold_idx == 0:
        torch.save(best_f_ck, FINE_CKPT_PATH)

    print(
        f"[Stage-2 F{fold_idx} Done] Elapsed={time.time() - t_f2:.1f}s | Best ep={best_ep} "
        f"(va_auroc={best_va_auroc:.4f}, va_ap={best_va_ap:.4f}, calibrated_temp={cal_temp:.3f})"
    )

    del (
        f_tr_loader,
        f_va_loader,
        f_model,
        f_criterion,
        f_optimizer,
        f_ema,
        f_scheduler,
        f_scaler,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print(f"[Stage-2 Ensemble Done] Total elapsed={time.time() - t_s2_all:.1f}s")


# =============================================================================
# 16. Identical Two-Stage Whole-Slide Streaming Inference & Candidate Extraction
# =============================================================================
coarse_infer_models = []
for fold_idx in range(2):
    ck = torch.load(COARSE_FOLD_CKPTS[fold_idx], map_location=DEVICE)
    enc_cands = ck.get(
        "encoder_candidates", STAGE1_FOLD_SPECS[fold_idx]["encoder_candidates"]
    )
    m_c = CoarseFPNUNet(
        encoder_candidates=enc_cands,
        fpn_dim=MODEL_CONFIG["coarse_fpn_dim"],
        dropout=MODEL_CONFIG["coarse_dropout"],
        drop_path_rate=MODEL_CONFIG["coarse_drop_path_rate"],
    ).to(DEVICE)
    m_c.load_state_dict(ck["state_dict"])
    m_c.eval()
    coarse_infer_models.append(m_c)
coarse_infer_model = coarse_infer_models[0]

fine_infer_models = []
for fold_idx in range(2):
    ck = torch.load(FINE_FOLD_CKPTS[fold_idx], map_location=DEVICE)
    enc_cands = ck.get(
        "encoder_candidates", STAGE2_FOLD_SPECS[fold_idx]["encoder_candidates"]
    )
    ctx_cands = ck.get(
        "ctx_encoder_candidates", STAGE2_FOLD_SPECS[fold_idx]["ctx_encoder_candidates"]
    )
    m_f = FineMultimodalRefiner(
        encoder_candidates=enc_cands,
        ctx_encoder_candidates=ctx_cands,
        num_tab_features=NUM_PATCH_FEATURES,
        tab_dim=MODEL_CONFIG["fine_tab_dim"],
        dropout=MODEL_CONFIG["fine_dropout"],
        drop_path_rate=MODEL_CONFIG["fine_drop_path_rate"],
        ctx_drop_path_rate=MODEL_CONFIG["fine_ctx_drop_path_rate"],
    ).to(DEVICE)
    m_f.load_state_dict(ck["state_dict"])
    m_f.eval()
    fine_infer_models.append(m_f)
fine_infer_model = fine_infer_models[0]

print(
    f"[Inference Ensemble Loaded] Stage-1={[m.encoder_name for m in coarse_infer_models]} | "
    f"Stage-2={[(m.encoder_name, m.ctx_encoder_name, round(float(m.logit_temp.item()), 3)) for m in fine_infer_models]}"
)

# Smooth 2D raised-cosine Hann blending window for seam-free 64px overlapping stitched heatmaps
_hann_1d = np.hanning(HM_SUB_SIZE).astype(np.float32)
_hann_1d = np.maximum(_hann_1d, 0.10)
HANN_WINDOW_2D = np.outer(_hann_1d, _hann_1d).astype(np.float32)

INFER_CONFIG = {
    "coarse_stride": 512,  # Native 512x512 TIFF-aligned stride at ~10x (1 S3 tile per crop, zero lock contention)
    "min_tissue_frac": 0.05,
    "coarse_batch_size": 24,
    "coarse_prefetch_chunk": 96,
    "io_workers": 36,
    "slide_workers": 2,  # Overlap 2 slides' S3 tile streaming with serialized GPU compute
    "preopen_workers": 4,
    "tta_trigger_threshold": 0.15,  # Run 2-view hflip TTA on tiles with max seg prob >= 0.15
    "proposal_threshold": 0.08,  # High-recall local peak extraction threshold
    "core_threshold": 0.45,  # High-confidence core threshold for decoupled CC capping
    "local_max_diam_um": 140.0,  # Local maxima window (~140 um)
    "nms_radius_um": 180.0,  # Physical NMS distance preserving distinct clustered micrometastases
    "intra_core_min_dist_um": 600.0,  # Min separation between peaks inside same high-confidence core
    "max_peaks_per_core": 4,  # Core-aware cap preventing 1 macromet core from flooding Stage-2
    "max_stage2_candidates": 36,  # Top candidates refined at ~20x+5x with 2-model 4-view D4 TTA
}


def _extract_candidates_from_heatmap(
    hm_prob: np.ndarray,
    hm_tile: np.ndarray,
    meta: dict,
    hm_mpp_x: float,
    hm_mpp_y: float,
    hm_disagree: np.ndarray = None,
) -> list:
    """
    Plateau-safe candidate extraction from stitched ~3.8 um/px heatmap decoupling:
      1. High-recall local peak extraction (prop_thr=0.08, nms_radius_um=180.0) with
         unblurred peak-coordinate refinement so sharp micrometastases snap to true peaks.
      2. High-confidence core capping (core_thr=0.45, intra_core_min_dist_um=600.0,
         max_peaks_per_core=4) preventing large macrometastases from flooding Stage-2.
      3. Blob probability mass (`prob_mass`) and Stage-1 cross-model disagreement extraction.
    """
    hm_h, hm_w = hm_prob.shape
    c_lvl = meta["coarse_level"]
    cw = float(meta["levels"][c_lvl]["width"])
    ch = float(meta["levels"][c_lvl]["height"])
    w0 = int(meta["level0_width"])
    h0 = int(meta["level0_height"])
    mpp_x0 = float(meta["mpp_x"])
    mpp_y0 = float(meta["mpp_y"])
    px_area_um2 = hm_mpp_x * hm_mpp_y

    hm_smooth = cv2.GaussianBlur(hm_prob, (5, 5), sigmaX=1.15)
    prop_thr = float(INFER_CONFIG["proposal_threshold"])
    core_thr = float(INFER_CONFIG["core_threshold"])
    fg_mask = (hm_smooth >= prop_thr).astype(np.uint8)
    if fg_mask.sum() == 0:
        return []

    num_fg_cc, fg_cc_labels, fg_cc_stats, _ = cv2.connectedComponentsWithStats(
        fg_mask, connectivity=8
    )
    core_mask = (hm_smooth >= core_thr).astype(np.uint8)
    num_core_cc, core_cc_labels, core_cc_stats, _ = cv2.connectedComponentsWithStats(
        core_mask, connectivity=8
    )

    k_px = max(7, int(round(INFER_CONFIG["local_max_diam_um"] / max(hm_mpp_x, 1e-3))))
    if k_px % 2 == 0:
        k_px += 1
    loc_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_px, k_px))
    dilated = cv2.dilate(hm_smooth, loc_kernel)
    is_loc_max = (hm_smooth >= dilated - 1e-6) & (hm_smooth >= prop_thr)

    min_fg_px = max(4, int(round(230.0 / max(px_area_um2, 1e-3))))
    valid_fg_lut = np.zeros(num_fg_cc, dtype=bool)
    if num_fg_cc > 1:
        valid_fg_lut[1:] = fg_cc_stats[1:, cv2.CC_STAT_AREA] >= min_fg_px
    fg_area_um2_lut = fg_cc_stats[:, cv2.CC_STAT_AREA].astype(np.float32) * px_area_um2
    core_area_um2_lut = (
        core_cc_stats[:, cv2.CC_STAT_AREA].astype(np.float32) * px_area_um2
    )
    hm_prob_flat64 = hm_prob.ravel().astype(np.float64)
    fg_prob_mass_lut = (
        np.bincount(
            fg_cc_labels.ravel(), weights=hm_prob_flat64, minlength=num_fg_cc
        ).astype(np.float32)
        * px_area_um2
    )
    core_prob_mass_lut = (
        np.bincount(
            core_cc_labels.ravel(), weights=hm_prob_flat64, minlength=num_core_cc
        ).astype(np.float32)
        * px_area_um2
    )

    intra_core_r_um = float(INFER_CONFIG["intra_core_min_dist_um"])
    intra_core_r2 = intra_core_r_um * intra_core_r_um
    max_per_core = int(INFER_CONFIG["max_peaks_per_core"])
    loc_area_r_px = max(8, int(round(150.0 / max(hm_mpp_x, 1e-3))))

    def _make_cand(hx: int, hy: int, core_id: int) -> dict:
        # Unblurred peak-coordinate refinement inside local 5x5 (~19um) neighborhood
        ry0 = max(0, hy - 2)
        ry1 = min(hm_h, hy + 3)
        rx0 = max(0, hx - 2)
        rx1 = min(hm_w, hx + 3)
        sub_comb = 0.90 * hm_prob[ry0:ry1, rx0:rx1] + 0.10 * hm_smooth[ry0:ry1, rx0:rx1]
        ref_idx = int(np.argmax(sub_comb))
        ref_dy, ref_dx = divmod(ref_idx, rx1 - rx0)
        rhx = rx0 + ref_dx
        rhy = ry0 + ref_dy

        cx_lvl = (rhx + 0.5) * HM_DOWNSAMPLE
        cy_lvl = (rhy + 0.5) * HM_DOWNSAMPLE
        x0 = max(0, min(w0 - 1, int(round(cx_lvl * (w0 / cw)))))
        y0 = max(0, min(h0 - 1, int(round(cy_lvl * (h0 / ch)))))

        y0_w = max(0, rhy - 3)
        y1_w = min(hm_h, rhy + 4)
        x0_w = max(0, rhx - 3)
        x1_w = min(hm_w, rhx + 4)
        coarse_peak = float(
            hm_prob[
                max(0, rhy - 1) : min(hm_h, rhy + 2),
                max(0, rhx - 1) : min(hm_w, rhx + 2),
            ].max()
        )
        coarse_smooth = float(hm_smooth[hy, hx])
        coarse_mean5 = float(hm_prob[y0_w:y1_w, x0_w:x1_w].mean())
        tile_p = float(hm_tile[rhy, rhx])

        if hm_disagree is not None:
            s1_dis = float(
                hm_disagree[
                    max(0, rhy - 2) : min(hm_h, rhy + 3),
                    max(0, rhx - 2) : min(hm_w, rhx + 3),
                ].mean()
            )
        else:
            s1_dis = 0.0

        fg_lbl = int(fg_cc_labels[hy, hx])
        blob_area_um2 = float(fg_area_um2_lut[fg_lbl]) if fg_lbl > 0 else 0.0
        fg_prob_mass = float(fg_prob_mass_lut[fg_lbl]) if fg_lbl > 0 else 0.0
        if core_id > 0:
            core_area_um2 = float(core_area_um2_lut[core_id])
            prob_mass = float(core_prob_mass_lut[core_id])
        else:
            ly0 = max(0, rhy - loc_area_r_px)
            ly1 = min(hm_h, rhy + loc_area_r_px + 1)
            lx0 = max(0, rhx - loc_area_r_px)
            lx1 = min(hm_w, rhx + loc_area_r_px + 1)
            loc_thr = max(prop_thr, 0.50 * coarse_smooth)
            loc_sel = hm_smooth[ly0:ly1, lx0:lx1] >= loc_thr
            core_area_um2 = float(loc_sel.sum() * px_area_um2)
            prob_mass = float(hm_prob[ly0:ly1, lx0:lx1][loc_sel].sum() * px_area_um2)

        return {
            "x0": x0,
            "y0": y0,
            "hx": int(rhx),
            "hy": int(rhy),
            "coarse_peak": coarse_peak,
            "coarse_smooth": coarse_smooth,
            "coarse_mean5": coarse_mean5,
            "tile_prob": tile_p,
            "blob_area_um2": blob_area_um2,
            "core_area_um2": core_area_um2,
            "prob_mass": prob_mass,
            "fg_prob_mass": fg_prob_mass,
            "s1_disagreement": s1_dis,
            "core_id": int(core_id),
        }

    raw_peaks = []

    # 1. Plateau-safe peak extraction & capping inside high-confidence cores (>= core_thr)
    for core_lbl in range(1, num_core_cc):
        bx = int(core_cc_stats[core_lbl, cv2.CC_STAT_LEFT])
        by = int(core_cc_stats[core_lbl, cv2.CC_STAT_TOP])
        bw = int(core_cc_stats[core_lbl, cv2.CC_STAT_WIDTH])
        bh = int(core_cc_stats[core_lbl, cv2.CC_STAT_HEIGHT])

        core_sub = core_cc_labels[by : by + bh, bx : bx + bw] == core_lbl
        prob_sub = hm_smooth[by : by + bh, bx : bx + bw]
        core_max_p = float(prob_sub[core_sub].max())

        lm_sub = is_loc_max[by : by + bh, bx : bx + bw] & core_sub
        ly, lx = np.nonzero(lm_sub)

        selected_pts = []
        if len(lx) == 0:
            masked_p = np.where(core_sub, prob_sub, -1.0)
            flat_idx = int(np.argmax(masked_p))
            py_rel, px_rel = divmod(flat_idx, bw)
            selected_pts.append((bx + px_rel, by + py_rel))
        elif len(lx) > 64:
            plateau_mask = (core_sub & (prob_sub >= core_max_p - 0.015)).astype(
                np.uint8
            )
            dist = cv2.distanceTransform(plateau_mask, cv2.DIST_L2, 5)
            p_idx = int(np.argmax(dist))
            py_rel, px_rel = divmod(p_idx, bw)
            selected_pts.append((bx + px_rel, by + py_rel))
            scores = prob_sub[ly, lx]
            order = np.argsort(-scores)[:48]
            for oi in order:
                selected_pts.append((bx + int(lx[oi]), by + int(ly[oi])))
        else:
            scores = prob_sub[ly, lx]
            order = np.argsort(-scores)
            for oi in order:
                selected_pts.append((bx + int(lx[oi]), by + int(ly[oi])))

        core_kept = []
        for hx, hy in selected_pts:
            cand = _make_cand(hx, hy, core_lbl)
            cx_um = cand["x0"] * mpp_x0
            cy_um = cand["y0"] * mpp_y0
            if any(
                (cx_um - p["x0"] * mpp_x0) ** 2 + (cy_um - p["y0"] * mpp_y0) ** 2
                < intra_core_r2
                for p in core_kept
            ):
                continue
            core_kept.append(cand)
            if len(core_kept) >= max_per_core:
                break
        raw_peaks.extend(core_kept)

    # 2. High-recall non-core local peaks (prop_thr <= p < core_thr), never merged by faint halos
    non_core_lm = is_loc_max & (core_cc_labels == 0) & valid_fg_lut[fg_cc_labels]
    nc_y, nc_x = np.nonzero(non_core_lm)
    if len(nc_x) > 0:
        nc_scores = hm_smooth[nc_y, nc_x]
        nc_order = np.argsort(-nc_scores)[:512]
        for oi in nc_order:
            raw_peaks.append(_make_cand(int(nc_x[oi]), int(nc_y[oi]), 0))

    raw_peaks.sort(
        key=lambda d: (0.65 * d["coarse_smooth"] + 0.35 * d["coarse_mean5"]),
        reverse=True,
    )

    nms_r_um = float(INFER_CONFIG["nms_radius_um"])
    kept = []
    core_counts = {}
    for cand in raw_peaks:
        cid = cand["core_id"]
        if cid > 0 and core_counts.get(cid, 0) >= max_per_core:
            continue
        cx_um = cand["x0"] * mpp_x0
        cy_um = cand["y0"] * mpp_y0
        too_close = False
        for prev in kept:
            dx_um = cx_um - prev["x0"] * mpp_x0
            dy_um = cy_um - prev["y0"] * mpp_y0
            req_r = (
                intra_core_r_um
                if (cid > 0 and cid == prev["core_id"])
                else nms_r_um
            )
            if (dx_um * dx_um + dy_um * dy_um) < (req_r * req_r):
                too_close = True
                break
        if not too_close:
            kept.append(cand)
            if cid > 0:
                core_counts[cid] = core_counts.get(cid, 0) + 1
            if len(kept) >= INFER_CONFIG["max_stage2_candidates"]:
                break
    return kept


@torch.no_grad()
def infer_slide_candidates(
    slide_id: str,
    coarse_net,
    fine_net,
    scaler: RobustScaler,
    io_pool: ThreadPoolExecutor,
    preopened_wsi: RemoteWSI = None,
    gpu_lock: threading.Lock = None,
) -> list:
    """
    Identical end-to-end two-stage streaming ensemble inference for ANY validation or test slide:
      1. Stream all tissue tiles at coarse_level (~0.95 um/px, ~10x) using overlapping stride=448
         (64px seamless Hann blending) with single-flight S3 tile deduplication.
      2. Average 2-model Stage-1 cross-family EMA ensemble on each GPU batch with selective
         2-view hflip TTA (triggered at max seg prob >= 0.08) and per-pixel disagreement tracking.
      3. Mask heatmap by image-derived tissue mask and extract decoupled high-recall / core-capped
         peaks with unblurred peak-coordinate refinement and blob probability mass.
      4. Stream ~20x high-res (256x256) crops + zero-S3-cost true ~5x (512->256) context crops
         from RAM cache, extract 29 H&E features, and run 2-model Stage-2 4-view D4 TTA.
    """
    coarse_models = (
        list(coarse_net) if isinstance(coarse_net, (list, tuple)) else [coarse_net]
    )
    fine_models = (
        list(fine_net) if isinstance(fine_net, (list, tuple)) else [fine_net]
    )

    meta = slide_metadata[slide_id]
    c_lvl = int(meta["coarse_level"])
    f_lvl = int(meta["fine_level"])
    c_info = meta["levels"][c_lvl]
    cw, ch = int(c_info["width"]), int(c_info["height"])
    tile_size = int(DATA_CONFIG["coarse_tile_size"])
    fine_size = int(DATA_CONFIG["fine_patch_size"])

    tiles = build_slide_coarse_grid(
        slide_id,
        stride=INFER_CONFIG["coarse_stride"],
        min_tissue_frac=INFER_CONFIG["min_tissue_frac"],
    )
    if len(tiles) == 0:
        tiles = build_slide_coarse_grid(
            slide_id,
            stride=INFER_CONFIG["coarse_stride"],
            min_tissue_frac=0.005,
        )
    if len(tiles) == 0:
        if preopened_wsi is not None:
            preopened_wsi._tile_cache.clear()
        return []

    if preopened_wsi is not None:
        wsi = preopened_wsi
    else:
        wsi = _open_wsi_prepared(slide_id, max_tile_cache=2048)

    hm_w = max(1, math.ceil(cw / HM_DOWNSAMPLE))
    hm_h = max(1, math.ceil(ch / HM_DOWNSAMPLE))
    hm_prob_sum = np.zeros((hm_h, hm_w), dtype=np.float32)
    hm_tile_sum = np.zeros((hm_h, hm_w), dtype=np.float32)
    hm_disagree_sum = np.zeros((hm_h, hm_w), dtype=np.float32)
    hm_weight = np.zeros((hm_h, hm_w), dtype=np.float32)

    def _fetch_coarse_tile(t_dict):
        rgb = wsi.read_region_level(
            c_lvl, t_dict["x0_lvl"], t_dict["y0_lvl"], tile_size, tile_size
        )
        return t_dict, preprocess_rgb_tensor(rgb)

    chunk_sz = INFER_CONFIG["coarse_prefetch_chunk"]
    bs = INFER_CONFIG["coarse_batch_size"]
    tta_thr = float(INFER_CONFIG.get("tta_trigger_threshold", 0.08))
    chunks = [tiles[i : i + chunk_sz] for i in range(0, len(tiles), chunk_sz)]

    # Pipeline S3 tile prefetching of chunk k+1 concurrently with GPU forward pass of chunk k
    pending_futs = [io_pool.submit(_fetch_coarse_tile, t) for t in chunks[0]]
    for c_idx in range(len(chunks)):
        fetched = [f.result() for f in pending_futs]
        if c_idx + 1 < len(chunks):
            pending_futs = [
                io_pool.submit(_fetch_coarse_tile, t) for t in chunks[c_idx + 1]
            ]
        else:
            pending_futs = []

        for b_start in range(0, len(fetched), bs):
            batch_items = fetched[b_start : b_start + bs]
            batch_cpu = torch.stack([it[1] for it in batch_items], dim=0)
            gpu_ctx = gpu_lock if gpu_lock is not None else nullcontext()
            with gpu_ctx:
                batch_t = batch_cpu.to(DEVICE, non_blocking=True)

                # 2-model Stage-1 probability averaging + selective 2-view hflip TTA + disagreement tracking
                with _amp_autocast(USE_AMP):
                    seg_p_list = []
                    tile_p_list = []
                    for cm in coarse_models:
                        out_orig = cm(batch_t)
                        seg_p_list.append(torch.sigmoid(out_orig["seg_logits"].float()))
                        tile_p_list.append(torch.sigmoid(out_orig["tile_logit"].float()))

                    seg_p_ens = torch.stack(seg_p_list, dim=0).mean(dim=0)
                    tile_max_p = seg_p_ens.amax(dim=(1, 2, 3))
                    tta_idx = torch.nonzero(
                        tile_max_p >= tta_thr, as_tuple=False
                    ).squeeze(1)
                    if tta_idx.numel() > 0:
                        flipped_b = torch.flip(batch_t[tta_idx], dims=[3])
                        for m_i, cm in enumerate(coarse_models):
                            out_flip = cm(flipped_b)
                            seg_p_flip = torch.flip(
                                torch.sigmoid(out_flip["seg_logits"].float()), dims=[3]
                            )
                            tile_p_flip = torch.sigmoid(out_flip["tile_logit"].float())
                            seg_p_list[m_i][tta_idx] = 0.5 * (
                                seg_p_list[m_i][tta_idx] + seg_p_flip
                            )
                            tile_p_list[m_i][tta_idx] = 0.5 * (
                                tile_p_list[m_i][tta_idx] + tile_p_flip
                            )

                    seg_p = torch.stack(seg_p_list, dim=0).mean(dim=0)
                    tile_p = torch.stack(tile_p_list, dim=0).mean(dim=0)
                    if len(seg_p_list) >= 2:
                        seg_dis = torch.abs(seg_p_list[0] - seg_p_list[1])
                    else:
                        seg_dis = torch.zeros_like(seg_p)

                    seg_sub = F.avg_pool2d(
                        seg_p, kernel_size=HM_DOWNSAMPLE, stride=HM_DOWNSAMPLE
                    ).squeeze(1)
                    dis_sub = F.avg_pool2d(
                        seg_dis, kernel_size=HM_DOWNSAMPLE, stride=HM_DOWNSAMPLE
                    ).squeeze(1)

                seg_sub_np = seg_sub.cpu().numpy()
                dis_sub_np = dis_sub.cpu().numpy()
                tile_p_np = tile_p.cpu().numpy()
                del batch_t, seg_p_list, tile_p_list, seg_p_ens, seg_p, tile_p, seg_dis, seg_sub, dis_sub

            for k_i, (t_dict, _) in enumerate(batch_items):
                hx0 = int(round(t_dict["x0_lvl"] / HM_DOWNSAMPLE))
                hy0 = int(round(t_dict["y0_lvl"] / HM_DOWNSAMPLE))
                hx1 = min(hm_w, hx0 + HM_SUB_SIZE)
                hy1 = min(hm_h, hy0 + HM_SUB_SIZE)
                ph = hy1 - hy0
                pw = hx1 - hx0
                if ph > 0 and pw > 0:
                    w_sub = HANN_WINDOW_2D[:ph, :pw]
                    hm_prob_sum[hy0:hy1, hx0:hx1] += seg_sub_np[k_i, :ph, :pw] * w_sub
                    hm_disagree_sum[hy0:hy1, hx0:hx1] += (
                        dis_sub_np[k_i, :ph, :pw] * w_sub
                    )
                    hm_tile_sum[hy0:hy1, hx0:hx1] += float(tile_p_np[k_i]) * w_sub
                    hm_weight[hy0:hy1, hx0:hx1] += w_sub

    valid_w = hm_weight > 1e-6
    hm_prob = np.zeros_like(hm_prob_sum)
    hm_tile = np.zeros_like(hm_tile_sum)
    hm_disagree = np.zeros_like(hm_disagree_sum)
    hm_prob[valid_w] = hm_prob_sum[valid_w] / hm_weight[valid_w]
    hm_tile[valid_w] = hm_tile_sum[valid_w] / hm_weight[valid_w]
    hm_disagree[valid_w] = hm_disagree_sum[valid_w] / hm_weight[valid_w]

    # Gate stitched heatmap with slightly dilated image-derived tissue mask
    with np.load(TISSUE_MASK_DIR / f"{slide_id}.npz") as z:
        tmask_thumb = z["tissue_mask"].astype(np.uint8)
    tmask_hm = cv2.resize(tmask_thumb, (hm_w, hm_h), interpolation=cv2.INTER_NEAREST)
    tmask_hm = cv2.dilate(
        tmask_hm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    )
    tmask_f = tmask_hm.astype(np.float32)
    hm_prob *= tmask_f
    hm_disagree *= tmask_f

    hm_mpp_x = float(c_info["mpp_x"]) * HM_DOWNSAMPLE
    hm_mpp_y = float(c_info["mpp_y"]) * HM_DOWNSAMPLE

    candidates = _extract_candidates_from_heatmap(
        hm_prob, hm_tile, meta, hm_mpp_x, hm_mpp_y, hm_disagree=hm_disagree
    )
    if len(candidates) == 0:
        wsi._tile_cache.clear()
        return []

    # Stage-2 Dual-Scale (~20x + true ~5x 512->256 from RAM cache) 2-model 4-view D4 TTA
    def _fetch_fine_and_ctx_crop(cand):
        rgb, _, _, _, _ = wsi.read_region_centered_level0(
            f_lvl, float(cand["x0"]), float(cand["y0"]), fine_size
        )
        # True ~5x (~486um FOV) context crop from RAM-cached coarse tiles (zero extra S3 reads)
        ctx_512, _, _, _, _ = wsi.read_region_centered_level0(
            c_lvl, float(cand["x0"]), float(cand["y0"]), fine_size * 2
        )
        ctx_rgb = cv2.resize(
            ctx_512, (fine_size, fine_size), interpolation=cv2.INTER_AREA
        )
        raw_feats = extract_patch_he_features(rgb)
        return preprocess_rgb_tensor(rgb), preprocess_rgb_tensor(ctx_rgb), raw_feats

    fine_futs = [io_pool.submit(_fetch_fine_and_ctx_crop, c) for c in candidates]
    fine_results = [f.result() for f in fine_futs]
    wsi._tile_cache.clear()

    fine_imgs_all = torch.stack([r[0] for r in fine_results], dim=0)
    ctx_imgs_all = torch.stack([r[1] for r in fine_results], dim=0)
    raw_feats_mat = np.stack([r[2] for r in fine_results], axis=0).astype(np.float32)
    raw_feats_mat = np.nan_to_num(raw_feats_mat, nan=0.0, posinf=0.0, neginf=0.0)
    scaled_feats_mat = scaler.transform(raw_feats_mat).astype(np.float32)
    tissue_frac_idx = PATCH_FEATURE_NAMES.index("tissue_frac")

    fine_probs_out = []
    fine_logits_out = []
    fine_dis_out = []
    fine_bs = 32
    for b_start in range(0, len(candidates), fine_bs):
        b_end = min(len(candidates), b_start + fine_bs)
        gpu_ctx = gpu_lock if gpu_lock is not None else nullcontext()
        with gpu_ctx:
            x_b = fine_imgs_all[b_start:b_end].to(DEVICE, non_blocking=True)
            c_b = ctx_imgs_all[b_start:b_end].to(DEVICE, non_blocking=True)
            t_b = torch.from_numpy(scaled_feats_mat[b_start:b_end]).to(
                DEVICE, non_blocking=True
            )

            # Synchronized paired 20x+5x 4-view D4 dihedral TTA (orig, hflip, vflip, rot90)
            view_pairs = [
                (x_b, c_b),
                (torch.flip(x_b, dims=[3]), torch.flip(c_b, dims=[3])),
                (torch.flip(x_b, dims=[2]), torch.flip(c_b, dims=[2])),
                (
                    torch.rot90(x_b, k=1, dims=[2, 3]),
                    torch.rot90(c_b, k=1, dims=[2, 3]),
                ),
            ]
            with _amp_autocast(USE_AMP):
                m_logits_list = []
                m_probs_list = []
                for fm in fine_models:
                    temp_m = fm.logit_temp.clamp(min=0.25, max=5.0)
                    logits_sum = torch.zeros(
                        x_b.size(0), device=DEVICE, dtype=torch.float32
                    )
                    for vx, vc in view_pairs:
                        logits_sum = logits_sum + fm(vx, vc, t_b).float()
                    cal_logits_m = (logits_sum / float(len(view_pairs))) / temp_m
                    m_logits_list.append(cal_logits_m)
                    m_probs_list.append(torch.sigmoid(cal_logits_m))

                cal_logits_ens = torch.stack(m_logits_list, dim=0).mean(dim=0)
                probs_ens = torch.stack(m_probs_list, dim=0).mean(dim=0)
                if len(m_probs_list) >= 2:
                    s2_dis_b = torch.abs(m_probs_list[0] - m_probs_list[1])
                else:
                    s2_dis_b = torch.zeros_like(probs_ens)

            fine_logits_out.append(cal_logits_ens.cpu().numpy())
            fine_probs_out.append(probs_ens.cpu().numpy())
            fine_dis_out.append(s2_dis_b.cpu().numpy())
            del x_b, c_b, t_b, view_pairs, m_logits_list, m_probs_list, cal_logits_ens, probs_ens, s2_dis_b

    fine_probs_np = np.concatenate(fine_probs_out, axis=0)
    fine_logits_np = np.concatenate(fine_logits_out, axis=0)
    fine_dis_np = np.concatenate(fine_dis_out, axis=0)
    for i, cand in enumerate(candidates):
        cand["fine_prob"] = float(fine_probs_np[i])
        cand["fine_logit"] = float(fine_logits_np[i])
        cand["s2_disagreement"] = float(fine_dis_np[i])
        cand["fine_tissue_frac"] = float(raw_feats_mat[i, tissue_frac_idx])

    return candidates


def candidates_to_detections(candidates: list, cfg: dict) -> list:
    """
    Deterministic, identical candidate-to-detection fusion function used on BOTH validation and test.
    Supports geometric ('geom') and calibrated log-odds ('log_odds') fusion combining:
      - Stage-1 cross-family ensemble confidence (~10x)
      - Stage-2 dual-scale (~20x + true ~5x) ensemble confidence
      - Tile-level context prior
      - Smooth blob probability mass (`prob_mass`) or core area support
      - Cross-model agreement / uncertainty penalties (`s1_disagreement`, `s2_disagreement`)
    """
    if not candidates:
        return []

    fusion_mode = str(cfg.get("fusion_mode", "log_odds"))
    w_fine = float(cfg["w_fine"])
    w_coarse = 1.0 - w_fine
    tile_power = float(cfg.get("tile_power", 0.10))
    area_ref = float(cfg.get("area_ref_um2", 12000.0))
    area_power = float(cfg.get("area_power", 0.0))
    mass_ref = float(cfg.get("mass_ref_um2", 8000.0))
    mass_power = float(cfg.get("mass_power", 0.0))
    s1_dis_pen = float(cfg.get("s1_dis_pen", 0.0))
    s2_dis_pen = float(cfg.get("s2_dis_pen", 0.0))
    min_score = float(cfg.get("min_score", 0.015))
    max_dets = int(cfg.get("max_dets", 35))

    dets = []
    for c in candidates:
        # Reject empty white-glass candidate crops at ~20x
        if c.get("fine_tissue_frac", 1.0) < 0.04:
            continue

        c_score = 0.60 * c["coarse_peak"] + 0.40 * c["coarse_mean5"]
        c_score = float(np.clip(c_score, 1e-5, 1.0 - 1e-5))
        f_score = float(np.clip(c["fine_prob"], 1e-5, 1.0 - 1e-5))
        s1_dis = float(c.get("s1_disagreement", 0.0))
        s2_dis = float(c.get("s2_disagreement", 0.0))
        prob_mass = float(c.get("prob_mass", c.get("core_area_um2", 400.0) * c_score))

        if fusion_mode == "log_odds":
            c_logit = math.log(c_score / (1.0 - c_score))
            f_logit = (
                float(c["fine_logit"])
                if "fine_logit" in c
                else math.log(f_score / (1.0 - f_score))
            )
            t_prob = float(np.clip(c["tile_prob"], 1e-4, 1.0 - 1e-4))
            t_logit = math.log(t_prob / (1.0 - t_prob))

            size_bias = 0.0
            if mass_power > 0.0 and mass_ref > 0.0:
                mass_ratio = min(1.0, max(prob_mass, 200.0) / mass_ref)
                size_bias = mass_power * math.log(max(mass_ratio, 1e-4))
            elif area_power > 0.0 and area_ref > 0.0:
                size_ratio = min(1.0, max(c["core_area_um2"], 400.0) / area_ref)
                size_bias = area_power * math.log(max(size_ratio, 1e-4))

            unc_pen = s1_dis_pen * s1_dis + s2_dis_pen * s2_dis

            fused_logit = (
                w_coarse * c_logit
                + w_fine * f_logit
                + tile_power * t_logit
                + size_bias
                - unc_pen
            )
            p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, fused_logit))))
        else:
            t_score = float(np.clip(0.65 + 0.35 * c["tile_prob"], 0.1, 1.0))
            if mass_power > 0.0 and mass_ref > 0.0:
                mass_ratio = max(prob_mass, 200.0) / mass_ref
                size_factor = float(np.clip(mass_ratio**mass_power, 0.50, 1.0))
            elif area_power > 0.0 and area_ref > 0.0:
                size_ratio = max(c["core_area_um2"], 400.0) / area_ref
                size_factor = float(np.clip(size_ratio**area_power, 0.55, 1.0))
            else:
                size_factor = 1.0

            unc_factor = math.exp(-(s1_dis_pen * s1_dis + s2_dis_pen * s2_dis))
            if w_fine <= 0.0:
                p = (c_score) * (t_score**tile_power) * size_factor * unc_factor
            else:
                p = (
                    (c_score**w_coarse)
                    * (f_score**w_fine)
                    * (t_score**tile_power)
                    * size_factor
                    * unc_factor
                )

        p = float(np.clip(p, 0.0, 1.0))
        if p >= min_score:
            dets.append((p, int(c["x0"]), int(c["y0"])))

    dets.sort(key=lambda t: t[0], reverse=True)
    return dets[:max_dets]


def write_predictions_csv(path: Path, slide_ids: list, preds_by_slide: dict):
    """Write competition-format CSV using json.dumps and csv.writer with strict coordinate bounds."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["slide_id", "detections"])
        for sid in slide_ids:
            meta = slide_metadata[sid]
            w0, h0 = int(meta["level0_width"]), int(meta["level0_height"])
            clean_dets = []
            for p, x, y in preds_by_slide.get(sid, []):
                pf = float(p)
                if not math.isfinite(pf):
                    continue
                pf = round(min(max(pf, 0.0), 1.0), 6)
                xi = max(0, min(w0 - 1, int(round(x))))
                yi = max(0, min(h0 - 1, int(round(y))))
                clean_dets.append([pf, xi, yi])
            writer.writerow([sid, json.dumps(clean_dets, separators=(",", ":"))])


def run_official_validation_scorer(preds_by_slide: dict, val_slide_ids: list) -> dict:
    """
    Write ./working/validation_predictions.csv in exact train.csv validation order
    and execute the official CAMELYON16 validation FROC scorer.
    """
    write_predictions_csv(VAL_PRED_PATH, val_slide_ids, preds_by_slide)
    subprocess.run(
        [
            sys.executable,
            SCORER_PATH,
            "--submission",
            str(VAL_PRED_PATH),
            "--output",
            str(VAL_SCORE_PATH),
        ],
        check=True,
    )
    with open(VAL_SCORE_PATH, "r") as f:
        result = json.load(f)
    return result


def run_slides_inference(
    slide_ids: list,
    coarse_models: list,
    fine_models: list,
    scaler: RobustScaler,
    label: str = "Inference",
    log_every: int = 25,
) -> dict:
    """
    Identical concurrent multi-slide streaming inference used on BOTH validation and test.
    Runs 2 slide threads sharing one GPU lock so S3 I/O on one slide overlaps with GPU
    compute on the other slide, eliminating per-slide cold-start and straggler stalls.
    """
    t0_inf = time.time()
    results = {}
    gpu_lock = threading.Lock()
    io_workers = int(INFER_CONFIG["io_workers"])
    slide_workers = int(INFER_CONFIG.get("slide_workers", 2))
    done_count = 0

    with ThreadPoolExecutor(max_workers=io_workers) as io_pool:
        def _run_one(sid: str):
            wsi = _open_wsi_prepared(sid, max_tile_cache=1536)
            return sid, infer_slide_candidates(
                sid,
                coarse_models,
                fine_models,
                scaler,
                io_pool,
                preopened_wsi=wsi,
                gpu_lock=gpu_lock,
            )

        with ThreadPoolExecutor(max_workers=slide_workers) as slide_pool:
            inflight = {}
            next_idx = 0
            max_queued = slide_workers + 2
            while next_idx < len(slide_ids) and len(inflight) < max_queued:
                sid = slide_ids[next_idx]
                inflight[slide_pool.submit(_run_one, sid)] = sid
                next_idx += 1

            while inflight:
                done_set, _ = wait(
                    list(inflight.keys()), return_when=FIRST_COMPLETED
                )
                for fut in done_set:
                    inflight.pop(fut)
                    sid, cands = fut.result()
                    results[sid] = cands
                    done_count += 1
                    if done_count % log_every == 0 or done_count == len(slide_ids):
                        n_cands = sum(len(v) for v in results.values())
                        print(
                            f"  {label} {done_count}/{len(slide_ids)} slides done "
                            f"(total_candidates={n_cands}, {time.time() - t0_inf:.1f}s)"
                        )
                    if next_idx < len(slide_ids):
                        nsid = slide_ids[next_idx]
                        inflight[slide_pool.submit(_run_one, nsid)] = nsid
                        next_idx += 1

    return results


# =============================================================================
# 17. End-to-End Inference on All 54 Fixed Validation Slides (Zero Leakage)
# =============================================================================
val_slide_ids = list(val_inference_df["slide_id"])
assert val_slide_ids == list(val_df["slide_id"]), "Validation slide order mismatch!"

print(
    f"[Validation Inference] Running identical 2-model ensemble streaming inference (stride={INFER_CONFIG['coarse_stride']}) "
    f"on {len(val_slide_ids)} validation slides..."
)
val_candidates_by_slide = run_slides_inference(
    val_slide_ids,
    coarse_infer_models,
    fine_infer_models,
    patch_feature_scaler,
    label="Validation",
    log_every=18,
)

with open(WORKING_DIR / "val_candidates.pkl", "wb") as f:
    pickle.dump(val_candidates_by_slide, f)


# =============================================================================
# 18. Official Validation FROC Evaluation & Principled Fusion Selection
# =============================================================================
fusion_grid = [
    {
        "name": "stage1_ens_only",
        "fusion_mode": "geom",
        "w_fine": 0.00,
        "tile_power": 0.12,
        "mass_ref_um2": 8000.0,
        "mass_power": 0.12,
        "s1_dis_pen": 0.50,
        "s2_dis_pen": 0.00,
        "min_score": 0.02,
        "max_dets": 35,
    },
    {
        "name": "logodds_c40_f60_area",
        "fusion_mode": "log_odds",
        "w_fine": 0.60,
        "tile_power": 0.10,
        "area_ref_um2": 12000.0,
        "area_power": 0.15,
        "mass_power": 0.00,
        "s1_dis_pen": 0.00,
        "s2_dis_pen": 0.00,
        "min_score": 0.015,
        "max_dets": 35,
    },
    {
        "name": "logodds_c40_f60_mass",
        "fusion_mode": "log_odds",
        "w_fine": 0.60,
        "tile_power": 0.10,
        "mass_ref_um2": 8000.0,
        "mass_power": 0.18,
        "s1_dis_pen": 0.00,
        "s2_dis_pen": 0.00,
        "min_score": 0.015,
        "max_dets": 35,
    },
    {
        "name": "logodds_c40_f60_mass_u1",
        "fusion_mode": "log_odds",
        "w_fine": 0.60,
        "tile_power": 0.10,
        "mass_ref_um2": 8000.0,
        "mass_power": 0.18,
        "s1_dis_pen": 1.00,
        "s2_dis_pen": 0.80,
        "min_score": 0.015,
        "max_dets": 35,
    },
    {
        "name": "logodds_c35_f65_mass_u1",
        "fusion_mode": "log_odds",
        "w_fine": 0.65,
        "tile_power": 0.08,
        "mass_ref_um2": 8000.0,
        "mass_power": 0.18,
        "s1_dis_pen": 1.00,
        "s2_dis_pen": 0.80,
        "min_score": 0.015,
        "max_dets": 35,
    },
    {
        "name": "logodds_c35_f65_mass_u2",
        "fusion_mode": "log_odds",
        "w_fine": 0.65,
        "tile_power": 0.08,
        "mass_ref_um2": 8000.0,
        "mass_power": 0.22,
        "s1_dis_pen": 1.80,
        "s2_dis_pen": 1.40,
        "min_score": 0.015,
        "max_dets": 35,
    },
    {
        "name": "geom_c35_f65_mass_u1",
        "fusion_mode": "geom",
        "w_fine": 0.65,
        "tile_power": 0.10,
        "mass_ref_um2": 8000.0,
        "mass_power": 0.12,
        "s1_dis_pen": 0.50,
        "s2_dis_pen": 0.40,
        "min_score": 0.015,
        "max_dets": 35,
    },
]

best_fusion_cfg = None
best_val_froc = -1.0
best_val_result = None
last_evaluated_name = None
fusion_eval_log = []

for cfg in fusion_grid:
    val_preds = {
        sid: candidates_to_detections(val_candidates_by_slide[sid], cfg)
        for sid in val_slide_ids
    }
    res = run_official_validation_scorer(val_preds, val_slide_ids)
    froc_score = float(res["score"])
    total_dets = sum(len(v) for v in val_preds.values())
    last_evaluated_name = cfg["name"]
    fusion_eval_log.append(
        {"name": cfg["name"], "froc": froc_score, "total_dets": total_dets}
    )
    print(
        f"[Official Val FROC] {cfg['name']:22s} -> FROC={froc_score:.6f} (total_dets={total_dets})"
    )
    if froc_score > best_val_froc:
        best_val_froc = froc_score
        best_fusion_cfg = cfg
        best_val_result = res

# Ensure working artifacts match the winning fusion configuration without redundant re-scoring
if last_evaluated_name != best_fusion_cfg["name"]:
    final_val_preds = {
        sid: candidates_to_detections(val_candidates_by_slide[sid], best_fusion_cfg)
        for sid in val_slide_ids
    }
    final_val_result = run_official_validation_scorer(final_val_preds, val_slide_ids)
else:
    final_val_result = best_val_result
validation_froc = float(final_val_result["score"])

with open(WORKING_DIR / "selected_fusion_config.json", "w") as f:
    json.dump(
        {
            "selected_config": best_fusion_cfg,
            "validation_froc": validation_froc,
            "all_evaluated": fusion_eval_log,
            "official_scorer_output": final_val_result,
        },
        f,
        indent=2,
    )

print(
    f"[Validation Selected] Config={best_fusion_cfg['name']} | Official FROC={validation_froc:.6f}"
)


# =============================================================================
# 19. Identical End-to-End Inference on All 129 Test Slides & Submission Generation
# =============================================================================
test_slide_ids = list(test_inference_df["slide_id"])
assert test_slide_ids == list(
    sample_submission["slide_id"]
), "Test slide order mismatch with sample_submission.csv!"

print(
    f"[Test Inference] Running identical 2-model ensemble streaming inference (stride={INFER_CONFIG['coarse_stride']}) "
    f"on {len(test_slide_ids)} test slides..."
)
test_candidates_by_slide = run_slides_inference(
    test_slide_ids,
    coarse_infer_models,
    fine_infer_models,
    patch_feature_scaler,
    label="Test",
    log_every=25,
)

with open(WORKING_DIR / "test_candidates.pkl", "wb") as f:
    pickle.dump(test_candidates_by_slide, f)

# Apply the EXACT same fusion function & selected config used on validation
final_test_preds = {
    sid: candidates_to_detections(test_candidates_by_slide[sid], best_fusion_cfg)
    for sid in test_slide_ids
}
write_predictions_csv(SUBMISSION_PATH, test_slide_ids, final_test_preds)


# =============================================================================
# 20. Strict Final Submission Integrity Verification
# =============================================================================
assert SUBMISSION_PATH.exists(), f"Missing submission file at {SUBMISSION_PATH}!"
sub_check_df = pd.read_csv(SUBMISSION_PATH)

assert list(sub_check_df.columns) == [
    "slide_id",
    "detections",
], f"Bad columns: {list(sub_check_df.columns)}"
assert len(sub_check_df) == len(
    test_df
), f"Row count mismatch: {len(sub_check_df)} vs {len(test_df)}"
assert list(sub_check_df["slide_id"]) == list(
    sample_submission["slide_id"]
), "slide_id order mismatch!"
assert not sub_check_df.isna().any().any(), "NaN values found in submission.csv!"

total_test_dets = 0
slides_with_dets = 0
max_conf_seen = 0.0

for row in sub_check_df.itertuples(index=False):
    sid = row.slide_id
    dets_parsed = json.loads(row.detections)
    assert isinstance(dets_parsed, list), f"Non-list detections for {sid}"
    meta = slide_metadata[sid]
    w0, h0 = int(meta["level0_width"]), int(meta["level0_height"])
    if len(dets_parsed) > 0:
        slides_with_dets += 1
    for item in dets_parsed:
        assert isinstance(item, list) and len(item) == 3, f"Bad triple in {sid}: {item}"
        p, x, y = item
        assert isinstance(p, (int, float)) and math.isfinite(p) and 0.0 <= p <= 1.0
        assert isinstance(x, int) and 0 <= x < w0
        assert isinstance(y, int) and 0 <= y < h0
        if p > max_conf_seen:
            max_conf_seen = float(p)
        total_test_dets += 1

print(
    f"[Submission Verified] Saved {SUBMISSION_PATH} | slides={len(sub_check_df)} | "
    f"slides_with_dets={slides_with_dets} | total_dets={total_test_dets} | max_p={max_conf_seen:.4f}"
)
print(f"Final Validation Score: {validation_froc}")
