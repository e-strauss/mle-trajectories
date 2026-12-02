import os
import re
import gc
import io
import csv
import sys
import copy
import math
import json
import time
import zlib
import struct
import pickle
import hashlib
import warnings
import threading
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from PIL import Image
from scipy import ndimage
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedShuffleSplit

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import timm
import timm.data

try:
    import tifffile

    HAS_TIFFFILE = True
except Exception:
    tifffile = None
    HAS_TIFFFILE = False

warnings.filterwarnings("ignore")
cv2.setNumThreads(1)

# =============================================================================
# 1. Global Configuration, Reproducibility, Device & Directory Setup
# =============================================================================
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_CUDA = DEVICE.type == "cuda"
USE_BF16 = USE_CUDA and torch.cuda.is_bf16_supported()
AMP_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
AMP_DEVICE_TYPE = "cuda" if USE_CUDA else "cpu"
USE_GRAD_SCALER = USE_CUDA and (not USE_BF16)

INPUT_DIR = Path("./input")
WORKING_DIR = Path("./working")
SUBMISSION_DIR = Path("./submission")

TISSUE_MASK_DIR = WORKING_DIR / "tissue_masks"
STAGE1_IMG_DIR = WORKING_DIR / "stage1_seg_tiles" / "images"
STAGE1_MSK_DIR = WORKING_DIR / "stage1_seg_tiles" / "masks"
STAGE2_IMG_DIR = WORKING_DIR / "stage2_hr_patches"

for d in [
    WORKING_DIR,
    SUBMISSION_DIR,
    TISSUE_MASK_DIR,
    STAGE1_IMG_DIR,
    STAGE1_MSK_DIR,
    STAGE2_IMG_DIR,
]:
    d.mkdir(parents=True, exist_ok=True)

# Dual-scale sampling, modeling & inference constants
TARGET_THUMB_DS = 128.0  # ~128x downsample for fast whole-slide tissue masking
TARGET_STAGE1_DS = 8.0  # ~8x downsample (Level 3, ~5x mag) for dense segmentation
TARGET_STAGE2_DS = 2.0  # ~2x downsample (Level 1, ~20x mag) for cellular verification
STAGE1_TILE_SIZE = 512  # 512x512 RGB tiles at ~Level 3 (~1mm x 1mm)
STAGE1_MASK_SIZE = 256  # 256x256 segmentation mask
STAGE2_PATCH_SIZE = 256  # 256x256 RGB patches at ~Level 1 (~125um x 125um)
MIN_TISSUE_FRAC = 0.05  # Tissue threshold for candidate tiles (train/val/test)
MAX_WORKERS_META = 24  # Concurrent S3 header/thumbnail workers
MAX_WORKERS_EXTRACT = 16  # Concurrent S3 tile/patch extraction workers

FEATURE_COLS = [
    "tissue_frac",
    "hem_mean",
    "hem_p90",
    "eosin_mean",
    "od_std",
    "border_dist_norm",
]
Z_FEATURE_COLS = [f"{c}_z" for c in FEATURE_COLS]
NUM_TAB_FEATURES = len(FEATURE_COLS)

STAGE1_EPOCHS = 10
STAGE2_EPOCHS = 10

SCORER_PATH = "/data/estrauss-ldap/camelyon16-v2/scripts/score_validation.py"
VAL_PRED_PATH = WORKING_DIR / "validation_predictions.csv"
VAL_SCORE_PATH = WORKING_DIR / "validation_score.json"
SUBMISSION_PATH = SUBMISSION_DIR / "submission.csv"

# =============================================================================
# 2. Remote S3 WSI Streaming, Stain Decomposition, Tissue Masking & XML Utilities
# =============================================================================
_THREAD_LOCAL = threading.local()


def get_http_session():
    """Return a thread-local persistent requests.Session with retry logic."""
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        retry = Retry(
            total=5,
            backoff_factor=0.4,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET", "HEAD"),
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=32, pool_maxsize=32)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _THREAD_LOCAL.session = sess
    return sess


def s3_uri_to_https(s3_uri, region="us-west-2"):
    """Convert s3://bucket/key to anonymous HTTPS virtual-hosted S3 URL."""
    if not isinstance(s3_uri, str):
        raise ValueError(f"Invalid S3 URI: {s3_uri}")
    if s3_uri.startswith("https://") or s3_uri.startswith("http://"):
        return s3_uri
    assert s3_uri.startswith("s3://"), f"Expected s3:// URI, got {s3_uri}"
    rest = s3_uri[5:]
    bucket, key = rest.split("/", 1)
    return f"https://{bucket}.s3.{region}.amazonaws.com/{key}"


def fetch_s3_bytes(s3_uri, region="us-west-2", timeout=60):
    """Fetch a small object (e.g. ASAP XML) directly from anonymous S3."""
    url = s3_uri_to_https(s3_uri, region=region)
    sess = get_http_session()
    for attempt in range(4):
        try:
            resp = sess.get(url, timeout=timeout)
            resp.raise_for_status()
            return resp.content
        except Exception:
            if attempt == 3:
                raise
            time.sleep(0.5 * (attempt + 1))


class RemoteRangeFile:
    """
    Seekable read-only file-like object backed by HTTP Range requests with an
    LRU aligned block cache. Enables tifffile/BigTIFF parsing and sparse tile
    reading directly from S3 without downloading full gigapixel slides.
    """

    def __init__(
        self,
        s3_uri,
        file_size=None,
        block_size=32768,
        max_blocks=128,
        region="us-west-2",
        timeout=45,
    ):
        self.s3_uri = s3_uri
        self.url = s3_uri_to_https(s3_uri, region=region)
        self.block_size = int(block_size)
        self.max_blocks = int(max_blocks)
        self.timeout = timeout
        self.pos = 0
        self.closed = False
        self._cache = OrderedDict()
        if file_size is not None and int(file_size) > 0:
            self.size = int(file_size)
        else:
            sess = get_http_session()
            resp = sess.head(self.url, timeout=self.timeout)
            resp.raise_for_status()
            self.size = int(resp.headers["Content-Length"])

    def _http_range(self, start, end_inclusive):
        if end_inclusive < start:
            return b""
        sess = get_http_session()
        headers = {"Range": f"bytes={start}-{end_inclusive}"}
        for attempt in range(5):
            try:
                resp = sess.get(self.url, headers=headers, timeout=self.timeout)
                if resp.status_code in (200, 206):
                    return resp.content
                resp.raise_for_status()
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(0.4 * (attempt + 1))
        raise RuntimeError(f"Failed range read {start}-{end_inclusive} from {self.url}")

    def _get_block(self, block_idx):
        if block_idx in self._cache:
            self._cache.move_to_end(block_idx)
            return self._cache[block_idx]
        start = block_idx * self.block_size
        if start >= self.size:
            return b""
        end = min(self.size - 1, start + self.block_size - 1)
        data = self._http_range(start, end)
        self._cache[block_idx] = data
        if len(self._cache) > self.max_blocks:
            self._cache.popitem(last=False)
        return data

    def pread(self, offset, length):
        """Read exact byte range without mutating stream cursor."""
        if length <= 0 or offset >= self.size:
            return b""
        end = min(self.size, offset + length)
        actual_len = end - offset
        if actual_len >= self.block_size // 2:
            return self._http_range(offset, end - 1)
        out = bytearray()
        cur = offset
        while cur < end:
            b_idx = cur // self.block_size
            b_off = cur % self.block_size
            blk = self._get_block(b_idx)
            if not blk:
                break
            take = min(len(blk) - b_off, end - cur)
            if take <= 0:
                break
            out.extend(blk[b_off : b_off + take])
            cur += take
        return bytes(out)

    def read(self, size=-1):
        if size is None or size < 0:
            size = self.size - self.pos
        data = self.pread(self.pos, size)
        self.pos += len(data)
        return data

    def seek(self, offset, whence=0):
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        elif whence == 2:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        self.pos = max(0, min(self.size, self.pos))
        return self.pos

    def tell(self):
        return self.pos

    def readable(self):
        return True

    def seekable(self):
        return True

    def writable(self):
        return False

    def flush(self):
        pass

    def close(self):
        self._cache.clear()
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def _parse_mpp_from_tags(page_tags):
    """Extract physical spacing (microns per pixel) from TIFF tags or ImageDescription."""
    mpp_x, mpp_y = None, None
    res_unit = page_tags.get("ResolutionUnit", None)
    x_res = page_tags.get("XResolution", None)
    y_res = page_tags.get("YResolution", None)

    def _rat_to_float(val):
        if val is None:
            return None
        if isinstance(val, (int, float)):
            return float(val) if val > 0 else None
        if isinstance(val, (tuple, list)) and len(val) == 2 and val[1] != 0:
            return float(val[0]) / float(val[1])
        return None

    xr = _rat_to_float(x_res)
    yr = _rat_to_float(y_res)
    if res_unit in (3, "CENTIMETER") and xr and yr:
        mpp_x = 10000.0 / xr
        mpp_y = 10000.0 / yr
    elif res_unit in (2, "INCH") and xr and yr:
        mpp_x = 25400.0 / xr
        mpp_y = 25400.0 / yr

    if mpp_x is not None and not (0.05 <= mpp_x <= 2.0):
        mpp_x = None
    if mpp_y is not None and not (0.05 <= mpp_y <= 2.0):
        mpp_y = None

    desc = page_tags.get("ImageDescription", "")
    if isinstance(desc, bytes):
        desc = desc.decode("utf-8", errors="ignore")
    if (mpp_x is None or mpp_y is None) and isinstance(desc, str) and desc:
        m = re.search(r"MPP\s*=\s*([0-9.]+)", desc, re.IGNORECASE)
        if m:
            v = float(m.group(1))
            if 0.05 <= v <= 2.0:
                mpp_x = mpp_x or v
                mpp_y = mpp_y or v
        m2 = re.search(r'PhysicalSizeX="([0-9.]+)"', desc)
        m3 = re.search(r'PhysicalSizeY="([0-9.]+)"', desc)
        if m2:
            v = float(m2.group(1))
            if 0.05 <= v <= 2.0:
                mpp_x = mpp_x or v
        if m3:
            v = float(m3.group(1))
            if 0.05 <= v <= 2.0:
                mpp_y = mpp_y or v
        m4 = re.findall(r"DICOM_PIXEL_SPACING[^>]*>([^<]+)<", desc)
        if m4:
            nums = re.findall(r"[0-9.eE+-]+", m4[0])
            if len(nums) >= 2:
                vx, vy = float(nums[0]) * 1000.0, float(nums[1]) * 1000.0
                if 0.05 <= vx <= 2.0:
                    mpp_x = mpp_x or vx
                if 0.05 <= vy <= 2.0:
                    mpp_y = mpp_y or vy

    if mpp_x is not None and mpp_y is None:
        mpp_y = mpp_x
    if mpp_y is not None and mpp_x is None:
        mpp_x = mpp_y
    return mpp_x, mpp_y


def _decode_jpeg_tile_pil(raw_bytes, jpegtables, tile_w, tile_h, photometric=None):
    """Fallback JPEG tile decoder combining TIFF JPEGTables and tile payload."""
    if jpegtables is not None and len(jpegtables) >= 2:
        jt = bytes(jpegtables)
        if jt[-2:] == b"\xff\xd9" and raw_bytes[:2] == b"\xff\xd8":
            stream = jt[:-2] + raw_bytes[2:]
        else:
            stream = jt + raw_bytes
    else:
        stream = raw_bytes
    img = Image.open(io.BytesIO(stream))
    if img.mode != "RGB":
        img = img.convert("RGB")
    arr = np.asarray(img, dtype=np.uint8)
    if arr.shape[0] != tile_h or arr.shape[1] != tile_w:
        out = np.full((tile_h, tile_w, 3), 245, dtype=np.uint8)
        hh = min(tile_h, arr.shape[0])
        ww = min(tile_w, arr.shape[1])
        out[:hh, :ww] = arr[:hh, :ww]
        arr = out
    return arr


class RemoteWSIReader:
    """
    High-efficiency remote multi-resolution TIFF/BigTIFF reader over S3.
    Uses tifffile with direct single-tile decoding and an LRU decoded-tile cache
    so only needed tissue tiles are transferred over the network.
    """

    def __init__(self, s3_uri, file_size=None, region="us-west-2", tile_cache_size=96):
        if not HAS_TIFFFILE:
            raise RuntimeError("tifffile is required for RemoteWSIReader")
        self.s3_uri = s3_uri
        self.file_size = file_size
        self.fh = RemoteRangeFile(s3_uri, file_size=file_size, region=region)
        self.tif = tifffile.TiffFile(self.fh)
        self.tile_cache_size = int(tile_cache_size)
        self._tile_cache = OrderedDict()
        self._raw_tile_cache = {}

        top_pages = list(self.tif.pages)
        if len(top_pages) > 1:
            candidate_pages = top_pages
        elif len(self.tif.series) > 0 and len(self.tif.series[0].levels) > 1:
            candidate_pages = [
                lvl.pages[0] for lvl in self.tif.series[0].levels if len(lvl.pages) > 0
            ]
        else:
            candidate_pages = top_pages

        valid_pages = [
            p for p in candidate_pages if p.imagewidth > 0 and p.imagelength > 0
        ]
        valid_pages.sort(key=lambda p: p.imagewidth * p.imagelength, reverse=True)
        p0 = valid_pages[0]
        w0, h0 = int(p0.imagewidth), int(p0.imagelength)
        aspect0 = w0 / max(1.0, float(h0))

        pyramid = []
        seen_dims = set()
        for p in valid_pages:
            pw, ph = int(p.imagewidth), int(p.imagelength)
            if (pw, ph) in seen_dims:
                continue
            asp = pw / max(1.0, float(ph))
            if abs(asp - aspect0) / max(aspect0, 1e-6) <= 0.08:
                seen_dims.add((pw, ph))
                pyramid.append(p)

        self.pages = pyramid
        self.level0_w = w0
        self.level0_h = h0

        tag_dict = {}
        for tname in (
            "ResolutionUnit",
            "XResolution",
            "YResolution",
            "ImageDescription",
        ):
            if tname in p0.tags:
                tag_dict[tname] = p0.tags[tname].value
        self.mpp_x, self.mpp_y = _parse_mpp_from_tags(tag_dict)

        self.levels = []
        for idx, p in enumerate(self.pages):
            pw, ph = int(p.imagewidth), int(p.imagelength)
            tw = int(p.tilewidth) if p.is_tiled else pw
            th = int(p.tilelength) if p.is_tiled else ph
            self.levels.append(
                {
                    "level_idx": idx,
                    "width": pw,
                    "height": ph,
                    "tile_w": tw,
                    "tile_h": th,
                    "is_tiled": bool(p.is_tiled),
                    "downsample_x": float(w0) / float(pw),
                    "downsample_y": float(h0) / float(ph),
                    "downsample": math.sqrt(
                        (float(w0) / float(pw)) * (float(h0) / float(ph))
                    ),
                    "compression": int(p.compression),
                    "photometric": int(p.photometric),
                }
            )

    def get_best_level_for_downsample(self, target_ds):
        """Return level index whose actual downsample is closest in log-space to target_ds."""
        best_idx = 0
        best_err = 1e9
        for info in self.levels:
            err = abs(math.log2(max(info["downsample"], 1e-6) / float(target_ds)))
            if err < best_err:
                best_err = err
                best_idx = info["level_idx"]
        return best_idx

    def prefetch_tiles(self, level_idx, tile_rcs, max_gap=65536, max_span=4194304):
        """Coalesce and prefetch compressed tile bytes for a batch of (tr, tc) tiles."""
        page = self.pages[level_idx]
        if not page.is_tiled or not tile_rcs:
            return
        tw = int(page.tilewidth)
        tiles_across = math.ceil(page.imagewidth / tw)
        offsets = page.dataoffsets
        bytecounts = page.databytecounts
        n_total = len(offsets)

        spans = []
        seen = set()
        for tr, tc in tile_rcs:
            key = (level_idx, int(tr), int(tc))
            if key in seen or key in self._tile_cache or key in self._raw_tile_cache:
                continue
            seen.add(key)
            tile_idx = int(tr) * tiles_across + int(tc)
            if 0 <= tile_idx < n_total:
                off = int(offsets[tile_idx])
                nb = int(bytecounts[tile_idx])
                if off > 0 and nb > 0:
                    spans.append((off, nb, key))

        if not spans:
            return
        spans.sort(key=lambda x: x[0])

        batches = []
        cur_start = spans[0][0]
        cur_end = spans[0][0] + spans[0][1]
        cur_items = [spans[0]]
        for off, nb, key in spans[1:]:
            end = off + nb
            if (off - cur_end) <= max_gap and (end - cur_start) <= max_span:
                cur_end = max(cur_end, end)
                cur_items.append((off, nb, key))
            else:
                batches.append((cur_start, cur_end, cur_items))
                cur_start = off
                cur_end = end
                cur_items = [(off, nb, key)]
        batches.append((cur_start, cur_end, cur_items))

        for b_start, b_end, items in batches:
            expected_len = b_end - b_start
            buf = self.fh._http_range(b_start, b_end - 1)
            if len(buf) != expected_len:
                continue
            for off, nb, key in items:
                rel = off - b_start
                if rel >= 0 and rel + nb <= len(buf):
                    self._raw_tile_cache[key] = buf[rel : rel + nb]

    def prefetch_regions(self, level_idx, regions, max_gap=65536, max_span=4194304):
        """Prefetch all TIFF tiles intersecting a batch of (x, y, w, h) regions."""
        page = self.pages[level_idx]
        if not page.is_tiled or not regions:
            return
        pw, ph = int(page.imagewidth), int(page.imagelength)
        tw, th = int(page.tilewidth), int(page.tilelength)
        rcs = []
        for x, y, w, h in regions:
            vx0 = max(0, int(x))
            vy0 = max(0, int(y))
            vx1 = min(pw, int(x) + int(w))
            vy1 = min(ph, int(y) + int(h))
            if vx1 <= vx0 or vy1 <= vy0:
                continue
            tc0 = vx0 // tw
            tc1 = (vx1 - 1) // tw
            tr0 = vy0 // th
            tr1 = (vy1 - 1) // th
            for tr in range(tr0, tr1 + 1):
                for tc in range(tc0, tc1 + 1):
                    rcs.append((tr, tc))
        self.prefetch_tiles(level_idx, rcs, max_gap=max_gap, max_span=max_span)

    def _decode_single_tile(self, level_idx, tr, tc):
        key = (level_idx, tr, tc)
        if key in self._tile_cache:
            self._tile_cache.move_to_end(key)
            return self._tile_cache[key]

        page = self.pages[level_idx]
        tw = int(page.tilewidth)
        th = int(page.tilelength)
        tiles_across = math.ceil(page.imagewidth / tw)
        tile_idx = tr * tiles_across + tc

        if tile_idx < 0 or tile_idx >= len(page.dataoffsets):
            arr = np.full((th, tw, 3), 245, dtype=np.uint8)
        else:
            offset = int(page.dataoffsets[tile_idx])
            nbytes = int(page.databytecounts[tile_idx])
            if offset == 0 or nbytes == 0:
                arr = np.full((th, tw, 3), 245, dtype=np.uint8)
            else:
                raw = self._raw_tile_cache.pop(key, None)
                if raw is None:
                    raw = self.fh.pread(offset, nbytes)
                jtables = getattr(page, "jpegtables", None)
                try:
                    seg, _, _ = page.decode(raw, tile_idx, jpegtables=jtables)
                    seg = np.squeeze(seg)
                    if seg.ndim == 2:
                        seg = np.stack([seg, seg, seg], axis=-1)
                    elif (
                        seg.ndim == 3
                        and seg.shape[0] in (3, 4)
                        and seg.shape[-1] not in (3, 4)
                    ):
                        seg = np.transpose(seg, (1, 2, 0))
                    if seg.shape[-1] == 4:
                        seg = seg[..., :3]
                    decoded = seg.astype(np.uint8, copy=False)
                except Exception:
                    if int(page.compression) in (6, 7):
                        decoded = _decode_jpeg_tile_pil(
                            raw, jtables, tw, th, page.photometric
                        )
                    else:
                        raise
                arr = decoded
                if arr.shape[0] != th or arr.shape[1] != tw:
                    pad = np.full((th, tw, 3), 245, dtype=np.uint8)
                    hh = min(th, arr.shape[0])
                    ww = min(tw, arr.shape[1])
                    pad[:hh, :ww] = arr[:hh, :ww]
                    arr = pad

        self._tile_cache[key] = arr
        if len(self._tile_cache) > self.tile_cache_size:
            self._tile_cache.popitem(last=False)
        return arr

    def read_level_full(self, level_idx, max_dim=2400):
        """Read an entire low-resolution pyramid level (resizing if larger than max_dim)."""
        page = self.pages[level_idx]
        if page.is_tiled:
            pw, ph = int(page.imagewidth), int(page.imagelength)
            tw, th = int(page.tilewidth), int(page.tilelength)
            n_cols = math.ceil(pw / tw)
            n_rows = math.ceil(ph / th)
            all_rcs = [(tr, tc) for tr in range(n_rows) for tc in range(n_cols)]
            self.prefetch_tiles(level_idx, all_rcs)
            arr = self.read_region_level(level_idx, 0, 0, pw, ph)
        else:
            arr = page.asarray()
            if arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1)
            elif (
                arr.ndim == 3
                and arr.shape[0] in (3, 4)
                and arr.shape[-1] not in (3, 4)
            ):
                arr = np.transpose(arr, (1, 2, 0))
            if arr.shape[-1] == 4:
                arr = arr[..., :3]
            arr = arr.astype(np.uint8, copy=False)
        h, w = arr.shape[:2]
        if max(h, w) > max_dim:
            scale = float(max_dim) / float(max(h, w))
            nw = max(1, int(round(w * scale)))
            nh = max(1, int(round(h * scale)))
            arr = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)
        return arr

    def read_region_level(self, level_idx, x, y, w, h, pad_value=245):
        """
        Read an RGB region (x, y, w, h) in level_idx pixel coordinates by decoding
        only the intersecting compressed TIFF tiles. Out-of-bounds areas are padded
        with glass-background color (pad_value).
        """
        page = self.pages[level_idx]
        pw, ph = int(page.imagewidth), int(page.imagelength)
        x, y, w, h = int(x), int(y), int(w), int(h)
        out = np.full((h, w, 3), pad_value, dtype=np.uint8)

        vx0 = max(0, x)
        vy0 = max(0, y)
        vx1 = min(pw, x + w)
        vy1 = min(ph, y + h)
        if vx1 <= vx0 or vy1 <= vy0:
            return out

        if not page.is_tiled:
            full = self.read_level_full(level_idx, max_dim=max(pw, ph) + 1)
            out[vy0 - y : vy1 - y, vx0 - x : vx1 - x] = full[vy0:vy1, vx0:vx1]
            return out

        tw, th = int(page.tilewidth), int(page.tilelength)
        tc0 = vx0 // tw
        tc1 = (vx1 - 1) // tw
        tr0 = vy0 // th
        tr1 = (vy1 - 1) // th

        for tr in range(tr0, tr1 + 1):
            ty0 = tr * th
            ty1 = min(ph, ty0 + th)
            iy0 = max(vy0, ty0)
            iy1 = min(vy1, ty1)
            if iy1 <= iy0:
                continue
            for tc in range(tc0, tc1 + 1):
                tx0 = tc * tw
                tx1 = min(pw, tx0 + tw)
                ix0 = max(vx0, tx0)
                ix1 = min(vx1, tx1)
                if ix1 <= ix0:
                    continue
                tile = self._decode_single_tile(level_idx, tr, tc)
                out[iy0 - y : iy1 - y, ix0 - x : ix1 - x] = tile[
                    iy0 - ty0 : iy1 - ty0, ix0 - tx0 : ix1 - tx0
                ]
        return out

    def close(self):
        self._tile_cache.clear()
        self._raw_tile_cache.clear()
        try:
            self.tif.close()
        except Exception:
            pass
        try:
            self.fh.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


DEFAULT_HE_MATRIX = np.array(
    [
        [0.650, 0.072],
        [0.704, 0.990],
        [0.286, 0.105],
    ],
    dtype=np.float32,
)
_OD_LUT = (-np.log((np.arange(256, dtype=np.float32) + 1.0) / 256.0)).astype(
    np.float32
)


class HEDStainDecomposer:
    """
    H&E Optical Density decomposer & Macenko-style stain normalizer/augmentor.
    Fit strictly on split=train tissue pixels, then apply deterministically to
    train, validation, and test images.
    """

    def __init__(self, stain_matrix=None, max_conc=None, rgb_mean=None, rgb_std=None):
        W = np.array(
            stain_matrix if stain_matrix is not None else DEFAULT_HE_MATRIX,
            dtype=np.float32,
        )
        W = W / (np.linalg.norm(W, axis=0, keepdims=True) + 1e-8)
        self.W = W
        self.W_pinv = np.linalg.pinv(self.W).astype(np.float32)
        self.max_conc = np.array(
            max_conc if max_conc is not None else [1.9705, 1.0308], dtype=np.float32
        )
        self.rgb_mean = np.array(
            rgb_mean if rgb_mean is not None else [0.70, 0.55, 0.72], dtype=np.float32
        )
        self.rgb_std = np.array(
            rgb_std if rgb_std is not None else [0.20, 0.22, 0.18], dtype=np.float32
        )

    @staticmethod
    def rgb_to_od(rgb):
        if isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8:
            return _OD_LUT[rgb]
        arr = np.asarray(rgb, dtype=np.float32)
        return -np.log((np.clip(arr, 0.0, 255.0) + 1.0) / 256.0)

    @staticmethod
    def od_to_rgb(od):
        rgb = 256.0 * np.exp(-np.clip(od, 0.0, 5.0)) - 1.0
        return np.clip(rgb, 0.0, 255.0).astype(np.uint8)

    def fit_from_rgb_pixels(self, rgb_pixels, beta=0.15, alpha=1.0):
        """
        Estimate global H&E stain vectors & concentration percentiles from
        sampled split=train tissue RGB pixels (N, 3).
        """
        rgb_pixels = np.asarray(rgb_pixels, dtype=np.float32)
        self.rgb_mean = (rgb_pixels.mean(axis=0) / 255.0).astype(np.float32)
        self.rgb_std = (rgb_pixels.std(axis=0) / 255.0 + 1e-6).astype(np.float32)

        od = self.rgb_to_od(rgb_pixels)
        od_hat = od[np.all(od > beta, axis=1)]
        if len(od_hat) < 500:
            return self

        cov = np.cov(od_hat.T)
        _, eigvecs = np.linalg.eigh(cov)
        V = eigvecs[:, [2, 1]]
        if V[0, 0] < 0:
            V[:, 0] = -V[:, 0]
        if V[0, 1] < 0:
            V[:, 1] = -V[:, 1]

        proj = od_hat @ V
        phi = np.arctan2(proj[:, 1], proj[:, 0])
        min_phi = np.percentile(phi, alpha)
        max_phi = np.percentile(phi, 100.0 - alpha)

        v1 = V @ np.array([math.cos(min_phi), math.sin(min_phi)], dtype=np.float32)
        v2 = V @ np.array([math.cos(max_phi), math.sin(max_phi)], dtype=np.float32)
        if v1[0] > v2[0]:
            W = np.stack([v1, v2], axis=1)
        else:
            W = np.stack([v2, v1], axis=1)
        W = np.abs(W)
        W = W / (np.linalg.norm(W, axis=0, keepdims=True) + 1e-8)

        self.W = W.astype(np.float32)
        self.W_pinv = np.linalg.pinv(self.W).astype(np.float32)
        conc = od_hat @ self.W_pinv.T
        self.max_conc = np.percentile(np.clip(conc, 0.0, None), 99.0, axis=0).astype(
            np.float32
        )
        return self

    def rgb_to_he(self, rgb):
        """Project RGB image (H, W, 3) to Hematoxylin & Eosin density maps (H, W, 2)."""
        od = self.rgb_to_od(rgb)
        he = od @ self.W_pinv.T
        return np.clip(he, 0.0, 4.0).astype(np.float32, copy=False)

    def augment_he(self, rgb, rng=None, alpha_range=0.18, beta_range=0.06):
        """Independently perturb Hematoxylin and Eosin stain concentrations in OD space."""
        if rng is None:
            rng = np.random
        od = self.rgb_to_od(rgb)
        a = rng.uniform(1.0 - alpha_range, 1.0 + alpha_range, size=(2,)).astype(
            np.float32
        )
        b = rng.uniform(-beta_range, beta_range, size=(2,)).astype(np.float32)
        M = np.eye(3, dtype=np.float32) + (self.W_pinv.T * (a - 1.0)) @ self.W.T
        shift = (b @ self.W.T).astype(np.float32)
        od_aug = od @ M + shift
        return self.od_to_rgb(od_aug)

    def to_dict(self):
        return {
            "stain_matrix": self.W.tolist(),
            "max_conc": self.max_conc.tolist(),
            "rgb_mean": self.rgb_mean.tolist(),
            "rgb_std": self.rgb_std.tolist(),
        }

    @classmethod
    def from_dict(cls, d):
        return cls(
            stain_matrix=d["stain_matrix"],
            max_conc=d["max_conc"],
            rgb_mean=d["rgb_mean"],
            rgb_std=d["rgb_std"],
        )


def compute_tissue_mask(thumb_rgb, stain_decomposer=None):
    """
    Unsupervised, artifact-resistant H&E tissue segmentation on a low-resolution
    slide thumbnail. Uses identical pixel-only rules across train, validation, and test.
    """
    h, w = thumb_rgb.shape[:2]
    hsv = cv2.cvtColor(thumb_rgb, cv2.COLOR_RGB2HSV)
    s_ch = hsv[..., 1]
    v_ch = hsv[..., 2]

    r = thumb_rgb[..., 0].astype(np.float32)
    g = thumb_rgb[..., 1].astype(np.float32)
    b = thumb_rgb[..., 2].astype(np.float32)

    if stain_decomposer is None:
        stain_decomposer = HEDStainDecomposer()
    od = stain_decomposer.rgb_to_od(thumb_rgb)
    od_norm = np.sqrt((od * od).sum(axis=-1))
    he = np.clip(od @ stain_decomposer.W_pinv.T, 0.0, 4.0).astype(
        np.float32, copy=False
    )
    hem = he[..., 0]
    eos = he[..., 1]

    not_glass = (od_norm > 0.12) & ~((r > 220) & (g > 220) & (b > 220))
    not_black = (v_ch > 28) & ((r + g + b) > 75)
    not_green_pen = ~((g > r + 15) & (g > b + 5))
    not_blue_pen = ~((b > r + 55) & (g > r + 20) & (s_ch > 100))
    is_he_tissue = ((hem + eos) > 0.14) | ((s_ch > 18) & (0.5 * (r + b) - g > -5.0))

    raw_mask = (
        not_glass & not_black & not_green_pen & not_blue_pen & is_he_tissue
    ).astype(np.uint8)

    k_close = max(5, int(round(min(h, w) * 0.008)) | 1)
    k_open = max(3, int(round(min(h, w) * 0.003)) | 1)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))

    mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel_close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    mask = ndimage.binary_fill_holes(mask > 0).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    min_cc_area = max(25, int(0.00015 * h * w))
    clean_mask = np.zeros_like(mask)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_cc_area:
            clean_mask[labels == lbl] = 1

    if clean_mask.sum() < 50:
        clean_mask = (not_glass & not_black).astype(np.uint8)

    if clean_mask.sum() > 0:
        dist = cv2.distanceTransform(clean_mask, cv2.DIST_L2, 5)
        d_max = float(np.percentile(dist[clean_mask > 0], 98)) + 1e-5
        border_dist_norm = np.clip(dist / d_max, 0.0, 1.0).astype(np.float32)
    else:
        border_dist_norm = np.zeros((h, w), dtype=np.float32)

    return clean_mask, he, border_dist_norm


def compute_patch_stain_features(rgb_patch, stain_decomposer, border_dist_val=0.5):
    """Compute compact, domain-engineered H&E and texture features for an RGB tile/patch."""
    h, w = rgb_patch.shape[:2]
    step = 4 if min(h, w) >= 256 else (2 if min(h, w) >= 128 else 1)
    sub = rgb_patch[::step, ::step]
    od = stain_decomposer.rgb_to_od(sub)
    he = np.clip(od @ stain_decomposer.W_pinv.T, 0.0, 4.0)
    hem = he[..., 0]
    eos = he[..., 1]
    od_mag = np.sqrt((od * od).sum(axis=-1))
    tissue_px = od_mag > 0.12
    tissue_frac = float(tissue_px.mean())
    if tissue_px.sum() > 8:
        hem_vals = hem[tissue_px]
        eos_vals = eos[tissue_px]
        hem_mean = float(hem_vals.mean())
        hem_p90 = float(np.percentile(hem_vals, 90))
        eos_mean = float(eos_vals.mean())
        od_std = float(od_mag[tissue_px].std())
    else:
        hem_mean = float(hem.mean())
        hem_p90 = float(np.percentile(hem, 90))
        eos_mean = float(eos.mean())
        od_std = float(od_mag.std())
    return {
        "tissue_frac": round(tissue_frac, 4),
        "hem_mean": round(hem_mean, 4),
        "hem_p90": round(hem_p90, 4),
        "eosin_mean": round(eos_mean, 4),
        "od_std": round(od_std, 4),
        "border_dist_norm": round(float(border_dist_val), 4),
    }


def build_level3_tissue_grid(
    slide_id,
    level0_w,
    level0_h,
    level_info,
    tissue_mask,
    he_maps,
    border_dist_norm,
    tile_size=512,
    stride=512,
    min_tissue_frac=0.05,
):
    """
    Generate dense Stage-1 (~Level 3) tissue tile coordinates and engineered
    thumbnail-level features for a slide. Identical logic across train/val/test.
    """
    lvl_w = int(level_info["width"])
    lvl_h = int(level_info["height"])
    ds_x = float(level_info["downsample_x"])
    ds_y = float(level_info["downsample_y"])
    lvl_idx = int(level_info["level_idx"])

    th, tw = tissue_mask.shape[:2]
    sx_to_thumb = float(tw) / float(lvl_w)
    sy_to_thumb = float(th) / float(lvl_h)

    rows = []
    for y in range(0, lvl_h, stride):
        for x in range(0, lvl_w, stride):
            tx0 = int(math.floor(x * sx_to_thumb))
            ty0 = int(math.floor(y * sy_to_thumb))
            tx1 = min(tw, max(tx0 + 1, int(math.ceil((x + tile_size) * sx_to_thumb))))
            ty1 = min(th, max(ty0 + 1, int(math.ceil((y + tile_size) * sy_to_thumb))))
            sub_mask = tissue_mask[ty0:ty1, tx0:tx1]
            if sub_mask.size == 0:
                continue
            t_frac = float(sub_mask.mean())
            if t_frac < min_tissue_frac:
                continue
            sub_hem = he_maps[ty0:ty1, tx0:tx1, 0]
            sub_eos = he_maps[ty0:ty1, tx0:tx1, 1]
            sub_bd = border_dist_norm[ty0:ty1, tx0:tx1]
            t_idx = sub_mask > 0
            hem_mean = float(sub_hem[t_idx].mean())
            hem_p90 = float(np.percentile(sub_hem[t_idx], 90))
            eos_mean = float(sub_eos[t_idx].mean())
            bd_mean = float(sub_bd[t_idx].mean())

            rows.append(
                {
                    "slide_id": slide_id,
                    "level_idx": lvl_idx,
                    "x_lvl": int(x),
                    "y_lvl": int(y),
                    "tile_size": int(tile_size),
                    "x0": int(round(x * ds_x)),
                    "y0": int(round(y * ds_y)),
                    "w0": int(round(tile_size * ds_x)),
                    "h0": int(round(tile_size * ds_y)),
                    "tissue_frac": round(t_frac, 4),
                    "hem_mean": round(hem_mean, 4),
                    "hem_p90": round(hem_p90, 4),
                    "eosin_mean": round(eos_mean, 4),
                    "border_dist_norm": round(bd_mean, 4),
                }
            )
    return rows


def parse_asap_xml(xml_bytes):
    """
    Parse CAMELYON16 ASAP XML annotations into ordered Level-0 polygon arrays.
    Tumor polygons minus Exclusion polygons define annotated tumor regions.
    """
    root = ET.fromstring(xml_bytes)
    tumor_polys = []
    exclusion_polys = []
    groups_seen = set()

    for ann in root.findall(".//Annotations/Annotation"):
        atype = ann.attrib.get("Type", "Polygon")
        if atype.lower() not in ("polygon", "spline", "rectangle"):
            continue
        group = ann.attrib.get("PartOfGroup", "").strip()
        groups_seen.add(group)
        g_low = group.lower()

        coords = []
        for c in ann.findall("./Coordinates/Coordinate"):
            try:
                order = float(c.attrib.get("Order", len(coords)))
                x = float(c.attrib["X"])
                y = float(c.attrib["Y"])
                coords.append((order, x, y))
            except Exception:
                continue
        if len(coords) < 3:
            continue
        coords.sort(key=lambda t: t[0])
        pts = np.array([[t[1], t[2]] for t in coords], dtype=np.float32)

        if g_low in ("exclusion", "_2", "normal"):
            exclusion_polys.append(pts)
        elif g_low in ("tumor", "_0", "_1", "metastases", "none", ""):
            tumor_polys.append(pts)
        else:
            tumor_polys.append(pts)

    return tumor_polys, exclusion_polys, groups_seen


def rasterize_tile_mask(
    tumor_polys,
    exclusion_polys,
    x_lvl,
    y_lvl,
    tile_size,
    scale_x,
    scale_y,
    mask_size,
    annotation_status="complete",
    tissue_mask_tile=None,
):
    """
    Rasterize exact Level-0 Tumor minus Exclusion polygons into a (mask_size, mask_size)
    uint8 target mask with floating-point coordinate alignment:
      0   = normal / background
      1   = annotated tumor
      255 = ignore (unmarked tissue on partial-annotation slides)
    """
    mask = np.zeros((mask_size, mask_size), dtype=np.uint8)
    ratio = float(mask_size) / float(tile_size)

    x0_min = x_lvl * scale_x
    y0_min = y_lvl * scale_y
    x0_max = (x_lvl + tile_size) * scale_x
    y0_max = (y_lvl + tile_size) * scale_y

    for poly in tumor_polys:
        if (
            poly[:, 0].max() < x0_min
            or poly[:, 0].min() > x0_max
            or poly[:, 1].max() < y0_min
            or poly[:, 1].min() > y0_max
        ):
            continue
        pts = np.empty_like(poly)
        pts[:, 0] = (poly[:, 0] / scale_x - x_lvl) * ratio
        pts[:, 1] = (poly[:, 1] / scale_y - y_lvl) * ratio
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)

    if mask.any() and len(exclusion_polys) > 0:
        for poly in exclusion_polys:
            if (
                poly[:, 0].max() < x0_min
                or poly[:, 0].min() > x0_max
                or poly[:, 1].max() < y0_min
                or poly[:, 1].min() > y0_max
            ):
                continue
            pts = np.empty_like(poly)
            pts[:, 0] = (poly[:, 0] / scale_x - x_lvl) * ratio
            pts[:, 1] = (poly[:, 1] / scale_y - y_lvl) * ratio
            cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 0)

    if annotation_status == "partial":
        if tissue_mask_tile is not None:
            tm = cv2.resize(
                tissue_mask_tile.astype(np.uint8),
                (mask_size, mask_size),
                interpolation=cv2.INTER_NEAREST,
            )
            unmarked_tissue = (mask == 0) & (tm > 0)
            mask[unmarked_tissue] = 255
        else:
            mask[mask == 0] = 255

    return mask


# =============================================================================
# 3. Dual-Scale Model Architectures, Losses, Optimizers & EMA (Step 2)
# =============================================================================
class GeM2d(nn.Module):
    """Generalized Mean Pooling preserving small focal micrometastasis activations."""

    def __init__(self, p=3.0, eps=1e-6, learnable=True):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * float(p)) if learnable else float(p)
        self.eps = eps

    def forward(self, x):
        p = (
            torch.clamp(self.p, 1.0, 6.0)
            if isinstance(self.p, nn.Parameter)
            else self.p
        )
        return (
            F.adaptive_avg_pool2d(x.clamp(min=self.eps).pow(p), (1, 1))
            .pow(1.0 / p)
            .flatten(1)
        )


class scSEBlock(nn.Module):
    """Concurrent Spatial and Channel Squeeze & Excitation for pathology recalibration."""

    def __init__(self, channels, reduction=8):
        super().__init__()
        mid = max(8, channels // reduction)
        self.cse = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.sse = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.cse(x) + x * self.sse(x)


class ConvBNAct(nn.Module):
    """Standard Conv2d + BatchNorm2d + SiLU block with optional spatial dropout."""

    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, dropout=0.0):
        super().__init__()
        layers = [
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class TabularFeatureEncoder(nn.Module):
    """Regularized MLP encoding z-scored H&E OD and subcapsular border-distance features."""

    def __init__(self, in_dim=6, out_dim=32, dropout=0.15):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, tab_feats):
        return self.net(tab_feats)


def _create_timm_backbone(preferred_names, pretrained=True, **kwargs):
    """Instantiate the first available timm pretrained model from a priority list."""
    last_err = None
    for name in preferred_names:
        try:
            model = timm.create_model(name, pretrained=pretrained, **kwargs)
            return model, name
        except Exception as e:
            last_err = e
    raise RuntimeError(
        f"Failed to create any timm backbone from {preferred_names}: {last_err}"
    )


class Stage1DualHeadUNetFPN(nn.Module):
    """
    Stage-1 whole-slide dense lesion segmentation + focal presence detector.
    - Encoder: ImageNet-22k/1k pretrained ConvNeXt-Tiny (4 hierarchical stages)
    - High-Resolution Stem: stride-2 conv branch directly on 512x512 input (256x256)
    - Decoder: Top-down FPN with scSE attention -> native 256x256 lesion logits
    - Auxiliary Tile Presence Head: LogSumExp focal peak + GeM(f4) + stain/border MLP
    """

    DEFAULT_BACKBONES = (
        "convnext_tiny.fb_in22k_ft_in1k",
        "convnext_tiny.fb_in1k",
        "convnext_tiny",
        "resnet34d",
    )

    def __init__(
        self,
        backbone_names=None,
        pretrained=True,
        fpn_dim=128,
        num_tab_features=6,
        decoder_dropout=0.15,
        head_dropout=0.25,
    ):
        super().__init__()
        candidates = (
            tuple(backbone_names)
            if backbone_names is not None
            else self.DEFAULT_BACKBONES
        )
        self.encoder, self.backbone_name = _create_timm_backbone(
            candidates,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
        )
        enc_channels = list(self.encoder.feature_info.channels())
        assert len(enc_channels) == 4, f"Expected 4 encoder stages, got {enc_channels}"
        self.num_tab_features = int(num_tab_features)
        self.fpn_dim = int(fpn_dim)

        self.hr_stem = nn.Sequential(
            ConvBNAct(3, 32, kernel_size=3, stride=2, padding=1),
            ConvBNAct(32, 32, kernel_size=3, stride=1, padding=1),
        )

        self.lat1 = nn.Conv2d(enc_channels[0], fpn_dim, kernel_size=1, bias=False)
        self.lat2 = nn.Conv2d(enc_channels[1], fpn_dim, kernel_size=1, bias=False)
        self.lat3 = nn.Conv2d(enc_channels[2], fpn_dim, kernel_size=1, bias=False)
        self.lat4 = nn.Conv2d(enc_channels[3], fpn_dim, kernel_size=1, bias=False)

        self.smooth4 = nn.Sequential(
            ConvBNAct(fpn_dim, fpn_dim, 3, 1, 1), scSEBlock(fpn_dim)
        )
        self.smooth3 = nn.Sequential(
            ConvBNAct(fpn_dim, fpn_dim, 3, 1, 1), scSEBlock(fpn_dim)
        )
        self.smooth2 = nn.Sequential(
            ConvBNAct(fpn_dim, fpn_dim, 3, 1, 1), scSEBlock(fpn_dim)
        )
        self.smooth1 = nn.Sequential(
            ConvBNAct(fpn_dim, fpn_dim, 3, 1, 1), scSEBlock(fpn_dim)
        )

        self.ms_fuse = nn.Sequential(
            ConvBNAct(
                fpn_dim * 4,
                fpn_dim,
                kernel_size=3,
                stride=1,
                padding=1,
                dropout=decoder_dropout,
            ),
            scSEBlock(fpn_dim),
        )

        self.refine_s2 = nn.Sequential(
            ConvBNAct(
                fpn_dim + 32,
                64,
                kernel_size=3,
                stride=1,
                padding=1,
                dropout=decoder_dropout,
            ),
            scSEBlock(64),
            ConvBNAct(64, 32, kernel_size=3, stride=1, padding=1),
        )
        self.seg_head = nn.Conv2d(32, 1, kernel_size=1)

        self.deep_gem = GeM2d(p=3.0, learnable=True)
        self.tab_encoder = TabularFeatureEncoder(
            in_dim=num_tab_features, out_dim=32, dropout=0.15
        )
        self.lse_temp = nn.Parameter(torch.tensor(4.0))
        self.tile_head = nn.Sequential(
            nn.Linear(enc_channels[3] + 32 + 2, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Dropout(head_dropout),
            nn.Linear(128, 1),
        )

        nn.init.constant_(self.seg_head.bias, -2.5)

    def _to_nchw(self, feat, expected_c):
        if (
            feat.ndim == 4
            and feat.shape[1] != expected_c
            and feat.shape[-1] == expected_c
        ):
            return feat.permute(0, 3, 1, 2).contiguous()
        return feat

    def forward(self, x, tab_feats=None):
        B = x.shape[0]
        enc_c = self.encoder.feature_info.channels()
        feats = self.encoder(x)
        f1 = self._to_nchw(feats[0], enc_c[0])
        f2 = self._to_nchw(feats[1], enc_c[1])
        f3 = self._to_nchw(feats[2], enc_c[2])
        f4 = self._to_nchw(feats[3], enc_c[3])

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

        s4_size = p1.shape[-2:]
        ms = torch.cat(
            [
                p1,
                F.interpolate(p2, size=s4_size, mode="bilinear", align_corners=False),
                F.interpolate(p3, size=s4_size, mode="bilinear", align_corners=False),
                F.interpolate(p4, size=s4_size, mode="bilinear", align_corners=False),
            ],
            dim=1,
        )
        ms = self.ms_fuse(ms)

        hr = self.hr_stem(x)
        ms_up = F.interpolate(
            ms, size=hr.shape[-2:], mode="bilinear", align_corners=False
        )
        dec = self.refine_s2(torch.cat([ms_up, hr], dim=1))
        seg_logits = self.seg_head(dec)

        flat_seg = seg_logits.flatten(1)
        temp = torch.clamp(self.lse_temp, 1.0, 12.0)
        lse_peak = (
            torch.logsumexp(flat_seg * temp, dim=1, keepdim=True)
            - math.log(flat_seg.shape[1])
        ) / temp
        seg_mean = flat_seg.mean(dim=1, keepdim=True)
        deep_vec = self.deep_gem(f4)

        if tab_feats is None:
            tab_feats = x.new_zeros((B, self.num_tab_features))
        tab_emb = self.tab_encoder(tab_feats)

        tile_in = torch.cat([deep_vec, tab_emb, lse_peak, seg_mean], dim=1)
        tile_logit = self.tile_head(tile_in)

        return {
            "seg_logits": seg_logits,
            "tile_logit": tile_logit,
        }


class Stage2CellularVerifier(nn.Module):
    """
    Stage-2 high-resolution (~20x, Level-1) cellular malignancy verifier.
    - Encoder: ImageNet-21k/1k pretrained EfficientNetV2-S
    - Pooling: Dual GeM + Global Max pooling
    - Multimodal Fusion: Visual embedding + z-scored H&E/border-distance MLP
    """

    DEFAULT_BACKBONES = (
        "tf_efficientnetv2_s.in21k_ft_in1k",
        "tf_efficientnetv2_s.in1k",
        "seresnext50_32x4d",
        "resnet50d",
    )

    def __init__(
        self,
        backbone_names=None,
        pretrained=True,
        num_tab_features=6,
        embed_dim=256,
        drop_rate=0.30,
        drop_path_rate=0.15,
    ):
        super().__init__()
        candidates = (
            tuple(backbone_names)
            if backbone_names is not None
            else self.DEFAULT_BACKBONES
        )
        self.encoder, self.backbone_name = _create_timm_backbone(
            candidates,
            pretrained=pretrained,
            num_classes=0,
            global_pool="",
            drop_path_rate=drop_path_rate,
        )
        self.num_tab_features = int(num_tab_features)

        with torch.no_grad():
            dummy = torch.zeros(1, 3, 256, 256)
            feat = self.encoder(dummy)
            vis_dim = int(feat.shape[1]) if feat.ndim == 4 else int(feat.shape[-1])
        self.vis_dim = vis_dim

        self.gem_pool = GeM2d(p=3.0, learnable=True)
        self.vis_proj = nn.Sequential(
            nn.LayerNorm(vis_dim * 2),
            nn.Dropout(drop_rate),
            nn.Linear(vis_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(inplace=True),
        )
        self.tab_encoder = TabularFeatureEncoder(
            in_dim=num_tab_features, out_dim=32, dropout=0.15
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim + 32),
            nn.Dropout(drop_rate),
            nn.Linear(embed_dim + 32, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Dropout(drop_rate * 0.7),
            nn.Linear(128, 1),
        )

    def forward(self, x, tab_feats=None):
        B = x.shape[0]
        feat_map = self.encoder(x)
        if feat_map.ndim == 4:
            g_pool = self.gem_pool(feat_map)
            m_pool = F.adaptive_max_pool2d(feat_map, (1, 1)).flatten(1)
            pooled = torch.cat([g_pool, m_pool], dim=1)
        else:
            pooled = torch.cat([feat_map, feat_map], dim=1)

        vis_emb = self.vis_proj(pooled)
        if tab_feats is None:
            tab_feats = x.new_zeros((B, self.num_tab_features))
        tab_emb = self.tab_encoder(tab_feats)

        fused = torch.cat([vis_emb, tab_emb], dim=1)
        logit = self.classifier(fused)
        return {
            "logit": logit,
            "embedding": vis_emb,
        }


class IgnoreAwareFROCDetectionLoss(nn.Module):
    """
    Composite Stage-1 loss:
      1. Ignore-masked Pixel Focal Loss (skips mask==255 on partial-annotation slides)
      2. Sample-weighted Ignore-masked Soft Tversky Loss
      3. Sample-weighted Auxiliary Tile Presence BCE Loss (with mild label smoothing)
    """

    def __init__(
        self,
        focal_alpha=0.75,
        focal_gamma=2.0,
        tversky_alpha=0.35,
        tversky_beta=0.65,
        focal_weight=1.0,
        tversky_weight=1.0,
        tile_bce_weight=0.35,
        ignore_index=255,
        smooth=1.0,
    ):
        super().__init__()
        self.focal_alpha = float(focal_alpha)
        self.focal_gamma = float(focal_gamma)
        self.tversky_alpha = float(tversky_alpha)
        self.tversky_beta = float(tversky_beta)
        self.focal_weight = float(focal_weight)
        self.tversky_weight = float(tversky_weight)
        self.tile_bce_weight = float(tile_bce_weight)
        self.ignore_index = int(ignore_index)
        self.smooth = float(smooth)

    def forward(self, outputs, masks, tile_targets=None, sample_weights=None):
        seg_logits = outputs["seg_logits"].squeeze(1)
        tile_logit = outputs["tile_logit"].squeeze(1)
        B = seg_logits.shape[0]

        if masks.ndim == 4:
            masks = masks.squeeze(1)
        if masks.shape[-2:] != seg_logits.shape[-2:]:
            masks = F.interpolate(
                masks.unsqueeze(1).float(),
                size=seg_logits.shape[-2:],
                mode="nearest",
            ).squeeze(1)

        valid = masks != self.ignore_index
        targets = (masks == 1).float()

        if sample_weights is None:
            sw = seg_logits.new_ones((B,))
        else:
            sw = sample_weights.to(seg_logits.device, dtype=seg_logits.dtype).view(B)
        sw_norm = sw / (sw.mean().clamp(min=1e-6))
        sw_spatial = sw_norm.view(B, 1, 1) * valid.float()

        bce = F.binary_cross_entropy_with_logits(seg_logits, targets, reduction="none")
        probs = torch.sigmoid(seg_logits)
        pt = torch.where(targets > 0.5, probs, 1.0 - probs)
        alpha_t = torch.where(targets > 0.5, self.focal_alpha, 1.0 - self.focal_alpha)
        focal_map = alpha_t * ((1.0 - pt).clamp(min=1e-6) ** self.focal_gamma) * bce
        valid_denom = sw_spatial.sum().clamp(min=1.0)
        focal_loss = (focal_map * sw_spatial).sum() / valid_denom

        p_f = probs.float() * sw_spatial.float()
        t_f = targets.float() * sw_spatial.float()

        tp = (p_f * targets.float()).sum()
        fp = (p_f * (1.0 - targets.float())).sum()
        fn = ((1.0 - probs.float()) * t_f).sum()
        tversky_index = (tp + self.smooth) / (
            tp + self.tversky_alpha * fp + self.tversky_beta * fn + self.smooth
        )
        tversky_loss = (1.0 - tversky_index).to(seg_logits.dtype)

        if tile_targets is None:
            tile_targets = (masks == 1).flatten(1).any(dim=1).float()
        else:
            tile_targets = tile_targets.to(
                seg_logits.device, dtype=seg_logits.dtype
            ).view(B)
        smooth_targets = tile_targets * 0.96 + 0.02
        tile_bce_per = F.binary_cross_entropy_with_logits(
            tile_logit, smooth_targets, reduction="none"
        )
        tile_loss = (tile_bce_per * sw_norm).mean()

        total_loss = (
            self.focal_weight * focal_loss
            + self.tversky_weight * tversky_loss
            + self.tile_bce_weight * tile_loss
        )
        return total_loss, {
            "focal": float(focal_loss.detach().item()),
            "tversky": float(tversky_loss.detach().item()),
            "tile_bce": float(tile_loss.detach().item()),
        }


class SampleWeightedFocalBCELoss(nn.Module):
    """Stage-2 cellular verifier sample-weighted Binary Focal Loss with label smoothing."""

    def __init__(self, alpha=0.55, gamma=1.5, label_smoothing=0.02):
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)

    def forward(self, outputs, targets, sample_weights=None):
        logits = (
            outputs["logit"].squeeze(1)
            if isinstance(outputs, dict)
            else outputs.squeeze(1)
        )
        B = logits.shape[0]
        targets_f = targets.to(logits.device, dtype=logits.dtype).view(B)

        if sample_weights is None:
            sw = logits.new_ones((B,))
        else:
            sw = sample_weights.to(logits.device, dtype=logits.dtype).view(B)
        sw_norm = sw / (sw.mean().clamp(min=1e-6))

        eps = self.label_smoothing
        smooth_y = targets_f * (1.0 - eps) + 0.5 * eps
        bce = F.binary_cross_entropy_with_logits(logits, smooth_y, reduction="none")
        probs = torch.sigmoid(logits)
        pt = torch.where(targets_f > 0.5, probs, 1.0 - probs)
        alpha_t = torch.where(targets_f > 0.5, self.alpha, 1.0 - self.alpha)
        focal = alpha_t * ((1.0 - pt).clamp(min=1e-6) ** self.gamma) * bce
        return (focal * sw_norm).mean()


def build_differential_adamw(
    model, backbone_lr=1.5e-4, head_lr=6.0e-4, weight_decay=1e-2
):
    """Build AdamW with differential backbone/head LRs and norm/bias no-decay grouping."""
    bb_decay, bb_no_decay = [], []
    hd_decay, hd_no_decay = [], []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_backbone = name.startswith("encoder.")
        no_decay = (
            (param.ndim <= 1) or name.endswith(".bias") or ("norm" in name.lower())
        )
        if is_backbone:
            (bb_no_decay if no_decay else bb_decay).append(param)
        else:
            (hd_no_decay if no_decay else hd_decay).append(param)

    param_groups = []
    if bb_decay:
        param_groups.append(
            {"params": bb_decay, "lr": backbone_lr, "weight_decay": weight_decay}
        )
    if bb_no_decay:
        param_groups.append(
            {"params": bb_no_decay, "lr": backbone_lr, "weight_decay": 0.0}
        )
    if hd_decay:
        param_groups.append(
            {"params": hd_decay, "lr": head_lr, "weight_decay": weight_decay}
        )
    if hd_no_decay:
        param_groups.append({"params": hd_no_decay, "lr": head_lr, "weight_decay": 0.0})

    return AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)


def build_cosine_warmup_scheduler(
    optimizer, total_epochs, warmup_epochs=2, min_lr_ratio=0.02
):
    """Epoch-level linear warmup followed by smooth cosine annealing."""
    total_epochs = max(1, int(total_epochs))
    warmup_epochs = max(0, min(int(warmup_epochs), total_epochs - 1))

    def lr_lambda(epoch):
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs + 1)
        progress = float(epoch - warmup_epochs) / float(
            max(1, total_epochs - warmup_epochs)
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


class ModelEMA:
    """Exponential Moving Average of model weights for robust cross-center generalization."""

    def __init__(self, model, decay=0.995):
        self.ema = copy.deepcopy(model).eval()
        self.decay = float(decay)
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(
                    msd[k].detach().to(v.device, dtype=v.dtype), alpha=1.0 - self.decay
                )
            else:
                v.copy_(msd[k])


# =============================================================================
# 4. STEP 1: Data Loading, S3 Header/Thumbnail Streaming & Feature Engineering
# =============================================================================
t0_global = time.time()
print(f"[Step 1] Pipeline initialized | device={DEVICE} | tifffile={HAS_TIFFFILE}")

raw_train_df = pd.read_csv(INPUT_DIR / "train.csv")
test_df = pd.read_csv(INPUT_DIR / "test.csv")
sample_sub_df = pd.read_csv(INPUT_DIR / "sample_submission.csv")

# Split FIRST before any preprocessing or annotation inspection
train_df = raw_train_df[raw_train_df["split"] == "train"].reset_index(drop=True)

# Structurally strip ALL label/annotation/center columns from validation slides
val_df = raw_train_df[raw_train_df["split"] == "validation"][
    ["slide_id", "image_uri", "image_size_bytes"]
].reset_index(drop=True)
test_df = test_df[["slide_id", "image_uri", "image_size_bytes"]].reset_index(drop=True)

assert list(test_df["slide_id"]) == list(
    sample_sub_df["slide_id"]
), "test.csv slide_id order does not match sample_submission.csv!"

print(
    f"[Step 1] Manifests loaded | train={len(train_df)} "
    f"(pos={(train_df['label']==1).sum()}, partial={(train_df['annotation_status']=='partial').sum()}, "
    f"neg={(train_df['label']==0).sum()}) | val={len(val_df)} | test={len(test_df)}"
)

all_slide_records = []
for split_name, df_s in [
    ("train", train_df),
    ("validation", val_df),
    ("test", test_df),
]:
    for row in df_s.itertuples(index=False):
        all_slide_records.append(
            {
                "slide_id": row.slide_id,
                "split": split_name,
                "image_uri": row.image_uri,
                "image_size_bytes": int(row.image_size_bytes),
            }
        )


def inspect_slide_header_and_thumb(rec):
    """Read slide pyramid metadata, MPP, and ~64x thumbnail directly from S3."""
    sid = rec["slide_id"]
    uri = rec["image_uri"]
    fsize = rec["image_size_bytes"]
    with RemoteWSIReader(uri, file_size=fsize, tile_cache_size=16) as reader:
        thumb_lvl = reader.get_best_level_for_downsample(TARGET_THUMB_DS)
        stage1_lvl = reader.get_best_level_for_downsample(TARGET_STAGE1_DS)
        stage2_lvl = reader.get_best_level_for_downsample(TARGET_STAGE2_DS)
        thumb_rgb = reader.read_level_full(thumb_lvl, max_dim=2048)

        meta = {
            "slide_id": sid,
            "split": rec["split"],
            "image_uri": uri,
            "image_size_bytes": fsize,
            "level0_w": int(reader.level0_w),
            "level0_h": int(reader.level0_h),
            "num_levels": len(reader.levels),
            "mpp_x": float(reader.mpp_x) if reader.mpp_x is not None else np.nan,
            "mpp_y": float(reader.mpp_y) if reader.mpp_y is not None else np.nan,
            "thumb_lvl": int(thumb_lvl),
            "thumb_w": int(thumb_rgb.shape[1]),
            "thumb_h": int(thumb_rgb.shape[0]),
            "stage1_lvl": int(stage1_lvl),
            "stage1_ds": float(reader.levels[stage1_lvl]["downsample"]),
            "stage2_lvl": int(stage2_lvl),
            "stage2_ds": float(reader.levels[stage2_lvl]["downsample"]),
        }
        levels_info = reader.levels
    return sid, meta, levels_info, thumb_rgb


t_s = time.time()
slide_meta_map = {}
slide_levels_map = {}
thumbs_cache = {}
failed_slides = []

with ThreadPoolExecutor(max_workers=MAX_WORKERS_META) as ex:
    futs = {
        ex.submit(inspect_slide_header_and_thumb, r): r["slide_id"]
        for r in all_slide_records
    }
    for fut in as_completed(futs):
        sid = futs[fut]
        try:
            s_id, meta, lvls, thumb_rgb = fut.result()
            slide_meta_map[s_id] = meta
            slide_levels_map[s_id] = lvls
            thumbs_cache[s_id] = thumb_rgb
        except Exception as e:
            failed_slides.append((sid, str(e)))

for sid, err in list(failed_slides):
    rec = next(r for r in all_slide_records if r["slide_id"] == sid)
    s_id, meta, lvls, thumb_rgb = inspect_slide_header_and_thumb(rec)
    slide_meta_map[s_id] = meta
    slide_levels_map[s_id] = lvls
    thumbs_cache[s_id] = thumb_rgb
    failed_slides.remove((sid, err))

assert len(slide_meta_map) == len(
    all_slide_records
), f"Missing slides: {len(all_slide_records) - len(slide_meta_map)}"

# Impute any missing MPP using ONLY split=train median (zero leakage)
train_mpps = [
    m["mpp_x"]
    for m in slide_meta_map.values()
    if m["split"] == "train" and not np.isnan(m["mpp_x"])
]
median_train_mpp = float(np.median(train_mpps)) if len(train_mpps) > 0 else 0.243
for m in slide_meta_map.values():
    if np.isnan(m["mpp_x"]):
        m["mpp_x"] = median_train_mpp
    if np.isnan(m["mpp_y"]):
        m["mpp_y"] = m["mpp_x"]

# Self-check tile decoding fidelity vs full-level read on first training slide
_first_sid = train_df["slide_id"].iloc[0]
_first_meta = slide_meta_map[_first_sid]
with RemoteWSIReader(
    _first_meta["image_uri"], file_size=_first_meta["image_size_bytes"]
) as _r:
    _tl = _first_meta["thumb_lvl"]
    _full = _r.read_level_full(_tl, max_dim=10000)
    _ch, _cw = min(256, _full.shape[0]), min(256, _full.shape[1])
    _reg = _r.read_region_level(_tl, 0, 0, _cw, _ch)
    _max_diff = float(
        np.abs(_full[:_ch, :_cw].astype(np.float32) - _reg.astype(np.float32)).mean()
    )

print(
    f"[Step 1] Read headers & thumbnails for {len(slide_meta_map)} slides in {time.time()-t_s:.1f}s "
    f"| train median MPP={median_train_mpp:.4f} um/px | tile-vs-full MAE={_max_diff:.3f}"
)

# Fit Macenko H&E Stain Reference STRICTLY on split=train tissue pixels
t_s = time.time()
rng_stain = np.random.RandomState(SEED)
train_tissue_rgb_samples = []

for sid in train_df["slide_id"].tolist():
    thumb = thumbs_cache[sid]
    tmask, _, _ = compute_tissue_mask(thumb, stain_decomposer=None)
    ys, xs = np.where(tmask > 0)
    if len(ys) > 0:
        n_pick = min(2500, len(ys))
        idx = rng_stain.choice(len(ys), size=n_pick, replace=False)
        train_tissue_rgb_samples.append(thumb[ys[idx], xs[idx]])

all_train_rgb = np.concatenate(train_tissue_rgb_samples, axis=0)
stain_decomposer = HEDStainDecomposer().fit_from_rgb_pixels(all_train_rgb)
stain_ref_dict = stain_decomposer.to_dict()
stain_ref_dict["median_train_mpp"] = median_train_mpp
with open(WORKING_DIR / "train_stain_reference.json", "w") as f:
    json.dump(stain_ref_dict, f, indent=2)

del train_tissue_rgb_samples, all_train_rgb
print(
    f"[Step 1] Fitted Macenko H&E stain reference on split=train in {time.time()-t_s:.1f}s "
    f"| RGB mean={np.round(stain_decomposer.rgb_mean, 3).tolist()} | maxC={np.round(stain_decomposer.max_conc, 3).tolist()}"
)

# Compute Unsupervised Tissue Masks & Dense Level-3 Tissue Grids (All 399 Slides)
t_s = time.time()
tissue_grid_rows = []
slide_border_dist_cache = {}
slide_tissue_mask_cache = {}

for rec in all_slide_records:
    sid = rec["slide_id"]
    meta = slide_meta_map[sid]
    thumb = thumbs_cache[sid]
    tmask, he_maps, border_dist = compute_tissue_mask(
        thumb, stain_decomposer=stain_decomposer
    )

    cv2.imwrite(str(TISSUE_MASK_DIR / f"{sid}.png"), (tmask * 255).astype(np.uint8))

    meta["tissue_frac_slide"] = round(float(tmask.mean()), 5)
    t_idx = tmask > 0
    meta["slide_hem_mean"] = (
        round(float(he_maps[..., 0][t_idx].mean()), 4) if t_idx.any() else 0.0
    )
    meta["slide_eos_mean"] = (
        round(float(he_maps[..., 1][t_idx].mean()), 4) if t_idx.any() else 0.0
    )

    lvl_info = slide_levels_map[sid][meta["stage1_lvl"]]
    grid_rows = build_level3_tissue_grid(
        slide_id=sid,
        level0_w=meta["level0_w"],
        level0_h=meta["level0_h"],
        level_info=lvl_info,
        tissue_mask=tmask,
        he_maps=he_maps,
        border_dist_norm=border_dist,
        tile_size=STAGE1_TILE_SIZE,
        stride=STAGE1_TILE_SIZE,
        min_tissue_frac=MIN_TISSUE_FRAC,
    )
    for r in grid_rows:
        r["split"] = rec["split"]
    meta["n_stage1_tissue_tiles"] = len(grid_rows)
    tissue_grid_rows.extend(grid_rows)

    if rec["split"] == "train":
        slide_tissue_mask_cache[sid] = tmask
        slide_border_dist_cache[sid] = border_dist

thumbs_cache.clear()
gc.collect()

slide_meta_df = pd.DataFrame([slide_meta_map[r["slide_id"]] for r in all_slide_records])
train_only_cols = train_df[
    [
        "slide_id",
        "label",
        "tumor_type",
        "center_id",
        "annotation_status",
        "annotation_uri",
    ]
]
slide_meta_df = slide_meta_df.merge(train_only_cols, on="slide_id", how="left")
slide_meta_df.to_csv(WORKING_DIR / "slide_metadata.csv", index=False)

with open(WORKING_DIR / "slide_levels.json", "w") as f:
    json.dump(slide_levels_map, f)

tissue_tiles_df = pd.DataFrame(tissue_grid_rows)
tissue_tiles_df.to_csv(WORKING_DIR / "tissue_tiles_all.csv", index=False)

tiles_by_split = tissue_tiles_df.groupby("split").size().to_dict()
print(
    f"[Step 1] Tissue masks & Level-3 grids built in {time.time()-t_s:.1f}s "
    f"| tissue tiles: {tiles_by_split} | mean tiles/val_slide={tiles_by_split.get('validation', 0)/len(val_df):.1f}"
)

# Parse ASAP XML Annotations for split=train Positives ONLY
t_s = time.time()
train_pos_df = train_df[train_df["label"] == 1].reset_index(drop=True)
train_polygons = {}
train_lesion_rows = []
all_groups_seen = set()


def _load_train_xml(row_dict):
    sid = row_dict["slide_id"]
    uri = row_dict["annotation_uri"]
    xml_bytes = fetch_s3_bytes(uri)
    t_polys, e_polys, groups = parse_asap_xml(xml_bytes)
    return sid, t_polys, e_polys, groups


with ThreadPoolExecutor(max_workers=12) as ex:
    futs = [ex.submit(_load_train_xml, r) for r in train_pos_df.to_dict("records")]
    for fut in as_completed(futs):
        sid, t_polys, e_polys, groups = fut.result()
        train_polygons[sid] = {"tumor": t_polys, "exclusion": e_polys}
        all_groups_seen.update(groups)

for row in train_pos_df.itertuples(index=False):
    sid = row.slide_id
    mpp = float(slide_meta_map[sid]["mpp_x"])
    t_polys = train_polygons[sid]["tumor"]
    for p_idx, poly in enumerate(t_polys):
        area_px = float(cv2.contourArea(poly.astype(np.float32)))
        xmin, ymin = float(poly[:, 0].min()), float(poly[:, 1].min())
        xmax, ymax = float(poly[:, 0].max()), float(poly[:, 1].max())
        bbox_w, bbox_h = xmax - xmin, ymax - ymin
        eq_diam_px = 2.0 * math.sqrt(max(area_px, 1.0) / math.pi)
        major_px = max(bbox_w, bbox_h, eq_diam_px)
        major_um = major_px * mpp
        area_um2 = area_px * (mpp**2)
        if major_um < 200.0:
            lcat = "itc"
        elif major_um <= 2000.0:
            lcat = "micro"
        else:
            lcat = "macro"
        cx = float(poly[:, 0].mean())
        cy = float(poly[:, 1].mean())
        train_lesion_rows.append(
            {
                "slide_id": sid,
                "poly_idx": p_idx,
                "annotation_status": row.annotation_status,
                "center_id": int(row.center_id),
                "xmin": xmin,
                "ymin": ymin,
                "xmax": xmax,
                "ymax": ymax,
                "cx": cx,
                "cy": cy,
                "area_px": round(area_px, 1),
                "major_um": round(major_um, 1),
                "area_um2": round(area_um2, 1),
                "lesion_category": lcat,
            }
        )

train_lesions_df = pd.DataFrame(train_lesion_rows)
train_lesions_df.to_csv(WORKING_DIR / "train_lesions.csv", index=False)
with open(WORKING_DIR / "train_polygons.pkl", "wb") as f:
    pickle.dump(train_polygons, f)

lcat_counts = train_lesions_df["lesion_category"].value_counts().to_dict()
print(
    f"[Step 1] Parsed {len(train_polygons)} split=train XMLs in {time.time()-t_s:.1f}s "
    f"| XML groups={sorted(all_groups_seen)} | polygons={len(train_lesions_df)} ({lcat_counts})"
)

# Curate Dual-Scale Training Datasets from split=train ONLY
train_tiles_by_slide = {
    sid: grp.reset_index(drop=True)
    for sid, grp in tissue_tiles_df[tissue_tiles_df["split"] == "train"].groupby(
        "slide_id"
    )
}
train_lesions_by_slide = {
    sid: grp.reset_index(drop=True) for sid, grp in train_lesions_df.groupby("slide_id")
}


def _slide_rng(slide_id, salt=0):
    h = int(hashlib.md5(f"{slide_id}_{SEED}_{salt}".encode()).hexdigest()[:8], 16)
    return np.random.RandomState(h)


def _sample_point_in_polygon(poly, exclusion_polys, rng, max_tries=40):
    """Sample a random Level-0 point strictly inside poly and outside exclusions."""
    xmin, ymin = float(poly[:, 0].min()), float(poly[:, 1].min())
    xmax, ymax = float(poly[:, 0].max()), float(poly[:, 1].max())
    poly_cv = poly.astype(np.float32)
    for _ in range(max_tries):
        x = rng.uniform(xmin, xmax)
        y = rng.uniform(ymin, ymax)
        if cv2.pointPolygonTest(poly_cv, (x, y), False) >= 0:
            in_excl = False
            for ep in exclusion_polys:
                if (
                    x >= ep[:, 0].min()
                    and x <= ep[:, 0].max()
                    and y >= ep[:, 1].min()
                    and y <= ep[:, 1].max()
                ):
                    if cv2.pointPolygonTest(ep.astype(np.float32), (x, y), False) >= 0:
                        in_excl = True
                        break
            if not in_excl:
                return x, y
    idx = rng.randint(0, len(poly))
    return float(poly[idx, 0]), float(poly[idx, 1])


def _point_in_any_tumor(x0, y0, tumor_polys, exclusion_polys):
    for p in tumor_polys:
        if (
            x0 < p[:, 0].min()
            or x0 > p[:, 0].max()
            or y0 < p[:, 1].min()
            or y0 > p[:, 1].max()
        ):
            continue
        if cv2.pointPolygonTest(p.astype(np.float32), (x0, y0), False) >= 0:
            for ep in exclusion_polys:
                if (
                    x0 < ep[:, 0].min()
                    or x0 > ep[:, 0].max()
                    or y0 < ep[:, 1].min()
                    or y0 > ep[:, 1].max()
                ):
                    continue
                if cv2.pointPolygonTest(ep.astype(np.float32), (x0, y0), False) >= 0:
                    return False
            return True
    return False


def _lookup_border_dist(border_dist_map, x0, y0, level0_w, level0_h):
    th, tw = border_dist_map.shape[:2]
    tx = int(np.clip(round((x0 / max(1.0, float(level0_w))) * (tw - 1)), 0, tw - 1))
    ty = int(np.clip(round((y0 / max(1.0, float(level0_h))) * (th - 1)), 0, th - 1))
    return float(border_dist_map[ty, tx])


def _select_stratified_negative_tiles(tile_df, n_target, rng):
    """65% high-hematoxylin dense lymphoid tissue + 35% diverse tissue."""
    if len(tile_df) <= n_target:
        return tile_df
    n_hard = int(round(0.65 * n_target))
    n_div = n_target - n_hard
    order = tile_df["hem_p90"].values.argsort()[::-1]
    top_pool = order[: max(n_hard * 2, min(len(order), 80))]
    chosen_hard = rng.choice(top_pool, size=min(n_hard, len(top_pool)), replace=False)
    rem = np.setdiff1d(order, chosen_hard)
    chosen_div = (
        rng.choice(rem, size=min(n_div, len(rem)), replace=False)
        if len(rem) > 0
        else np.array([], dtype=int)
    )
    chosen = np.concatenate([chosen_hard, chosen_div])
    return tile_df.iloc[chosen].reset_index(drop=True)


def extract_dual_scale_for_train_slide(row_dict):
    """Extract Stage-1 (512x512 @ ~Level 3) and Stage-2 (256x256 @ ~Level 1) samples."""
    sid = row_dict["slide_id"]
    label = int(row_dict["label"])
    ann_status = str(row_dict["annotation_status"])
    center_id = int(row_dict["center_id"])

    meta = slide_meta_map[sid]
    lvls = slide_levels_map[sid]
    s1_info = lvls[meta["stage1_lvl"]]
    s2_info = lvls[meta["stage2_lvl"]]

    s1_lvl = s1_info["level_idx"]
    s1_w, s1_h = int(s1_info["width"]), int(s1_info["height"])
    s1_sx, s1_sy = float(s1_info["downsample_x"]), float(s1_info["downsample_y"])

    s2_lvl = s2_info["level_idx"]
    s2_w, s2_h = int(s2_info["width"]), int(s2_info["height"])
    s2_sx, s2_sy = float(s2_info["downsample_x"]), float(s2_info["downsample_y"])

    tmask_thumb = slide_tissue_mask_cache[sid]
    bdist_thumb = slide_border_dist_cache[sid]
    th, tw = tmask_thumb.shape[:2]

    rng1 = _slide_rng(sid, salt=101)
    rng2 = _slide_rng(sid, salt=202)

    s1_records = []
    s2_records = []

    t_polys = train_polygons[sid]["tumor"] if sid in train_polygons else []
    e_polys = train_polygons[sid]["exclusion"] if sid in train_polygons else []
    lesions_df = train_lesions_by_slide.get(sid, pd.DataFrame())
    slide_tiles = train_tiles_by_slide.get(sid, pd.DataFrame())

    # Plan Stage-1 tile coordinates (Level 3, 512x512)
    s1_candidates = []
    if label == 1 and len(t_polys) > 0:
        micro_rows = lesions_df[lesions_df["lesion_category"] == "micro"]
        macro_rows = lesions_df[lesions_df["lesion_category"] == "macro"]
        itc_rows = lesions_df[lesions_df["lesion_category"] == "itc"]

        for lr in micro_rows.itertuples(index=False):
            if len(s1_candidates) >= 28:
                break
            n_rep = 2 if len(micro_rows) <= 10 else 1
            for _ in range(n_rep):
                jx = rng1.uniform(-STAGE1_TILE_SIZE * 0.25, STAGE1_TILE_SIZE * 0.25)
                jy = rng1.uniform(-STAGE1_TILE_SIZE * 0.25, STAGE1_TILE_SIZE * 0.25)
                xl = int(
                    np.clip(
                        round(lr.cx / s1_sx - STAGE1_TILE_SIZE / 2.0 + jx),
                        0,
                        max(0, s1_w - STAGE1_TILE_SIZE),
                    )
                )
                yl = int(
                    np.clip(
                        round(lr.cy / s1_sy - STAGE1_TILE_SIZE / 2.0 + jy),
                        0,
                        max(0, s1_h - STAGE1_TILE_SIZE),
                    )
                )
                s1_candidates.append((xl, yl, "pos_micro", 1))

        n_macro_budget = max(14, 42 - len(s1_candidates))
        if len(macro_rows) > 0:
            per_macro = max(2, n_macro_budget // len(macro_rows))
            for lr in macro_rows.itertuples(index=False):
                poly = t_polys[int(lr.poly_idx)]
                n_b = max(1, int(round(per_macro * 0.7)))
                v_idx = rng1.choice(len(poly), size=min(n_b, len(poly)), replace=False)
                for vi in v_idx:
                    vx, vy = float(poly[vi, 0]), float(poly[vi, 1])
                    xl = int(
                        np.clip(
                            round(
                                vx / s1_sx
                                - STAGE1_TILE_SIZE / 2.0
                                + rng1.uniform(-64, 64)
                            ),
                            0,
                            max(0, s1_w - STAGE1_TILE_SIZE),
                        )
                    )
                    yl = int(
                        np.clip(
                            round(
                                vy / s1_sy
                                - STAGE1_TILE_SIZE / 2.0
                                + rng1.uniform(-64, 64)
                            ),
                            0,
                            max(0, s1_h - STAGE1_TILE_SIZE),
                        )
                    )
                    s1_candidates.append((xl, yl, "pos_boundary", 0))
                n_i = max(1, per_macro - n_b)
                for _ in range(n_i):
                    px, py = _sample_point_in_polygon(poly, e_polys, rng1)
                    xl = int(
                        np.clip(
                            round(px / s1_sx - STAGE1_TILE_SIZE / 2.0),
                            0,
                            max(0, s1_w - STAGE1_TILE_SIZE),
                        )
                    )
                    yl = int(
                        np.clip(
                            round(py / s1_sy - STAGE1_TILE_SIZE / 2.0),
                            0,
                            max(0, s1_h - STAGE1_TILE_SIZE),
                        )
                    )
                    s1_candidates.append((xl, yl, "pos_macro", 0))

        if len(s1_candidates) < 8 and len(itc_rows) > 0:
            for lr in itc_rows.head(10).itertuples(index=False):
                xl = int(
                    np.clip(
                        round(lr.cx / s1_sx - STAGE1_TILE_SIZE / 2.0),
                        0,
                        max(0, s1_w - STAGE1_TILE_SIZE),
                    )
                )
                yl = int(
                    np.clip(
                        round(lr.cy / s1_sy - STAGE1_TILE_SIZE / 2.0),
                        0,
                        max(0, s1_h - STAGE1_TILE_SIZE),
                    )
                )
                s1_candidates.append((xl, yl, "pos_itc", 0))

        if ann_status == "complete" and len(slide_tiles) > 0:
            neg_pool = []
            for tr in slide_tiles.itertuples(index=False):
                overlaps = False
                for lr in lesions_df.itertuples(index=False):
                    if not (
                        tr.x0 + tr.w0 < lr.xmin
                        or tr.x0 > lr.xmax
                        or tr.y0 + tr.h0 < lr.ymin
                        or tr.y0 > lr.ymax
                    ):
                        overlaps = True
                        break
                if not overlaps:
                    neg_pool.append(tr)
            if len(neg_pool) > 0:
                neg_df = pd.DataFrame(neg_pool)
                chosen_neg = _select_stratified_negative_tiles(
                    neg_df, n_target=22, rng=rng1
                )
                for tr in chosen_neg.itertuples(index=False):
                    s1_candidates.append(
                        (int(tr.x_lvl), int(tr.y_lvl), "neg_same_slide", 0)
                    )
    else:
        if len(slide_tiles) > 0:
            chosen_neg = _select_stratified_negative_tiles(
                slide_tiles, n_target=26, rng=rng1
            )
            for tr in chosen_neg.itertuples(index=False):
                s1_candidates.append(
                    (int(tr.x_lvl), int(tr.y_lvl), "neg_normal_slide", 0)
                )

    dedup_s1 = []
    seen_grid = set()
    for xl, yl, ttype, hmic in s1_candidates:
        gk = (xl // 64, yl // 64)
        if gk not in seen_grid:
            seen_grid.add(gk)
            dedup_s1.append((xl, yl, ttype, hmic))

    # Plan Stage-2 high-resolution cellular patch coordinates (Level 1, 256x256)
    s2_candidates = []
    if label == 1 and len(t_polys) > 0:
        micro_rows = lesions_df[lesions_df["lesion_category"] == "micro"]
        macro_rows = lesions_df[lesions_df["lesion_category"] == "macro"]
        itc_rows = lesions_df[lesions_df["lesion_category"] == "itc"]

        if len(micro_rows) > 0:
            per_m = min(14, max(4, 48 // len(micro_rows)))
            for lr in micro_rows.itertuples(index=False):
                poly = t_polys[int(lr.poly_idx)]
                for _ in range(per_m):
                    px, py = _sample_point_in_polygon(poly, e_polys, rng2)
                    x2 = int(
                        np.clip(
                            round(px / s2_sx - STAGE2_PATCH_SIZE / 2.0),
                            0,
                            max(0, s2_w - STAGE2_PATCH_SIZE),
                        )
                    )
                    y2 = int(
                        np.clip(
                            round(py / s2_sy - STAGE2_PATCH_SIZE / 2.0),
                            0,
                            max(0, s2_h - STAGE2_PATCH_SIZE),
                        )
                    )
                    s2_candidates.append((x2, y2, 1, "pos_micro", "micro"))

        n_mac_budget = max(25, 85 - len(s2_candidates))
        if len(macro_rows) > 0:
            per_mac = max(4, n_mac_budget // len(macro_rows))
            for lr in macro_rows.itertuples(index=False):
                poly = t_polys[int(lr.poly_idx)]
                for k in range(per_mac):
                    if k < per_mac // 2:
                        vi = rng2.randint(0, len(poly))
                        px = float(poly[vi, 0]) + rng2.uniform(-80, 80)
                        py = float(poly[vi, 1]) + rng2.uniform(-80, 80)
                        if not _point_in_any_tumor(px, py, [poly], e_polys):
                            px, py = _sample_point_in_polygon(poly, e_polys, rng2)
                        ptype = "pos_boundary"
                    else:
                        px, py = _sample_point_in_polygon(poly, e_polys, rng2)
                        ptype = "pos_macro"
                    x2 = int(
                        np.clip(
                            round(px / s2_sx - STAGE2_PATCH_SIZE / 2.0),
                            0,
                            max(0, s2_w - STAGE2_PATCH_SIZE),
                        )
                    )
                    y2 = int(
                        np.clip(
                            round(py / s2_sy - STAGE2_PATCH_SIZE / 2.0),
                            0,
                            max(0, s2_h - STAGE2_PATCH_SIZE),
                        )
                    )
                    s2_candidates.append((x2, y2, 1, ptype, "macro"))

        if len(s2_candidates) < 20 and len(itc_rows) > 0:
            for lr in itc_rows.head(15).itertuples(index=False):
                poly = t_polys[int(lr.poly_idx)]
                for _ in range(2):
                    px, py = _sample_point_in_polygon(poly, e_polys, rng2)
                    x2 = int(
                        np.clip(
                            round(px / s2_sx - STAGE2_PATCH_SIZE / 2.0),
                            0,
                            max(0, s2_w - STAGE2_PATCH_SIZE),
                        )
                    )
                    y2 = int(
                        np.clip(
                            round(py / s2_sy - STAGE2_PATCH_SIZE / 2.0),
                            0,
                            max(0, s2_h - STAGE2_PATCH_SIZE),
                        )
                    )
                    s2_candidates.append((x2, y2, 1, "pos_itc", "itc"))

        if ann_status == "complete" and len(slide_tiles) > 0:
            neg_tiles_s2 = _select_stratified_negative_tiles(
                slide_tiles, n_target=24, rng=rng2
            )
            n_added = 0
            for tr in neg_tiles_s2.itertuples(index=False):
                for _ in range(3):
                    if n_added >= 40:
                        break
                    px0 = tr.x0 + rng2.uniform(0.15, 0.85) * tr.w0
                    py0 = tr.y0 + rng2.uniform(0.15, 0.85) * tr.h0
                    if not _point_in_any_tumor(px0, py0, t_polys, e_polys):
                        tx = int(
                            np.clip(
                                round((px0 / meta["level0_w"]) * (tw - 1)), 0, tw - 1
                            )
                        )
                        ty = int(
                            np.clip(
                                round((py0 / meta["level0_h"]) * (th - 1)), 0, th - 1
                            )
                        )
                        if tmask_thumb[ty, tx] > 0:
                            x2 = int(
                                np.clip(
                                    round(px0 / s2_sx - STAGE2_PATCH_SIZE / 2.0),
                                    0,
                                    max(0, s2_w - STAGE2_PATCH_SIZE),
                                )
                            )
                            y2 = int(
                                np.clip(
                                    round(py0 / s2_sy - STAGE2_PATCH_SIZE / 2.0),
                                    0,
                                    max(0, s2_h - STAGE2_PATCH_SIZE),
                                )
                            )
                            s2_candidates.append(
                                (x2, y2, 0, "neg_same_slide", "negative")
                            )
                            n_added += 1
    else:
        if len(slide_tiles) > 0:
            neg_tiles_s2 = _select_stratified_negative_tiles(
                slide_tiles, n_target=32, rng=rng2
            )
            for tr in neg_tiles_s2.itertuples(index=False):
                base_x0 = tr.x0 + rng2.uniform(0.2, 0.8) * tr.w0
                base_y0 = tr.y0 + rng2.uniform(0.2, 0.8) * tr.h0
                for dx_off, dy_off in [(0, 0), (STAGE2_PATCH_SIZE, 0)]:
                    px0 = base_x0 + dx_off * s2_sx
                    py0 = base_y0 + dy_off * s2_sy
                    tx = int(
                        np.clip(round((px0 / meta["level0_w"]) * (tw - 1)), 0, tw - 1)
                    )
                    ty = int(
                        np.clip(round((py0 / meta["level0_h"]) * (th - 1)), 0, th - 1)
                    )
                    if tmask_thumb[ty, tx] > 0:
                        x2 = int(
                            np.clip(
                                round(px0 / s2_sx - STAGE2_PATCH_SIZE / 2.0),
                                0,
                                max(0, s2_w - STAGE2_PATCH_SIZE),
                            )
                        )
                        y2 = int(
                            np.clip(
                                round(py0 / s2_sy - STAGE2_PATCH_SIZE / 2.0),
                                0,
                                max(0, s2_h - STAGE2_PATCH_SIZE),
                            )
                        )
                        s2_candidates.append(
                            (x2, y2, 0, "neg_normal_slide", "negative")
                        )

    s1_tw = max(1, int(s1_info["tile_w"]))
    s1_th = max(1, int(s1_info["tile_h"]))
    dedup_s1.sort(key=lambda c: (c[1] // s1_th, c[0] // s1_tw))

    s2_tw = max(1, int(s2_info["tile_w"]))
    s2_th = max(1, int(s2_info["tile_h"]))
    s2_candidates.sort(key=lambda c: (c[1] // s2_th, c[0] // s2_tw))

    with RemoteWSIReader(
        meta["image_uri"], file_size=meta["image_size_bytes"], tile_cache_size=128
    ) as reader:
        reader.prefetch_regions(
            s1_lvl,
            [(xl, yl, STAGE1_TILE_SIZE, STAGE1_TILE_SIZE) for xl, yl, _, _ in dedup_s1],
        )
        for idx, (xl, yl, ttype, hmic) in enumerate(dedup_s1):
            rgb = reader.read_region_level(
                s1_lvl, xl, yl, STAGE1_TILE_SIZE, STAGE1_TILE_SIZE
            )

            tx0 = int(np.clip(math.floor((xl / max(1.0, float(s1_w))) * tw), 0, tw - 1))
            ty0 = int(np.clip(math.floor((yl / max(1.0, float(s1_h))) * th), 0, th - 1))
            tx1 = int(
                np.clip(
                    math.ceil(((xl + STAGE1_TILE_SIZE) / max(1.0, float(s1_w))) * tw),
                    tx0 + 1,
                    tw,
                )
            )
            ty1 = int(
                np.clip(
                    math.ceil(((yl + STAGE1_TILE_SIZE) / max(1.0, float(s1_h))) * th),
                    ty0 + 1,
                    th,
                )
            )
            tmask_sub = tmask_thumb[ty0:ty1, tx0:tx1]

            mask = rasterize_tile_mask(
                tumor_polys=t_polys,
                exclusion_polys=e_polys,
                x_lvl=xl,
                y_lvl=yl,
                tile_size=STAGE1_TILE_SIZE,
                scale_x=s1_sx,
                scale_y=s1_sy,
                mask_size=STAGE1_MASK_SIZE,
                annotation_status=ann_status if label == 1 else "negative",
                tissue_mask_tile=tmask_sub,
            )

            tumor_frac = float((mask == 1).mean())
            ignore_frac = float((mask == 255).mean())

            cx0 = (xl + STAGE1_TILE_SIZE * 0.5) * s1_sx
            cy0 = (yl + STAGE1_TILE_SIZE * 0.5) * s1_sy
            bdist_val = _lookup_border_dist(
                bdist_thumb, cx0, cy0, meta["level0_w"], meta["level0_h"]
            )
            feats = compute_patch_stain_features(
                rgb, stain_decomposer, border_dist_val=bdist_val
            )

            if feats["tissue_frac"] < 0.03 and tumor_frac == 0.0:
                continue
            if ann_status == "partial" and tumor_frac == 0.0:
                continue

            if hmic == 1 and tumor_frac > 0:
                sw = 3.0
            elif ttype == "pos_boundary" and tumor_frac > 0:
                sw = 2.0
            elif tumor_frac > 0:
                sw = 1.5
            elif ttype == "neg_same_slide":
                sw = 1.25
            else:
                sw = 1.0

            tile_name = f"{sid}_s1_{idx:04d}"
            img_rel = f"stage1_seg_tiles/images/{tile_name}.jpg"
            msk_rel = f"stage1_seg_tiles/masks/{tile_name}.png"
            cv2.imwrite(
                str(WORKING_DIR / img_rel),
                cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), 95],
            )
            cv2.imwrite(str(WORKING_DIR / msk_rel), mask)

            s1_records.append(
                {
                    "tile_id": tile_name,
                    "slide_id": sid,
                    "split": "train",
                    "center_id": center_id,
                    "annotation_status": ann_status,
                    "slide_label": label,
                    "tile_type": ttype,
                    "has_tumor": int(tumor_frac > 0),
                    "has_micro": int(hmic),
                    "tumor_frac": round(tumor_frac, 5),
                    "ignore_frac": round(ignore_frac, 5),
                    "sample_weight": sw,
                    "x_lvl": xl,
                    "y_lvl": yl,
                    "level_idx": s1_lvl,
                    "img_path": img_rel,
                    "mask_path": msk_rel,
                    **feats,
                }
            )

        reader.prefetch_regions(
            s2_lvl,
            [
                (x2, y2, STAGE2_PATCH_SIZE, STAGE2_PATCH_SIZE)
                for x2, y2, _, _, _ in s2_candidates
            ],
        )
        for idx, (x2, y2, plabel, ptype, lcat) in enumerate(s2_candidates):
            rgb = reader.read_region_level(
                s2_lvl, x2, y2, STAGE2_PATCH_SIZE, STAGE2_PATCH_SIZE
            )
            cx0 = (x2 + STAGE2_PATCH_SIZE * 0.5) * s2_sx
            cy0 = (y2 + STAGE2_PATCH_SIZE * 0.5) * s2_sy
            bdist_val = _lookup_border_dist(
                bdist_thumb, cx0, cy0, meta["level0_w"], meta["level0_h"]
            )
            feats = compute_patch_stain_features(
                rgb, stain_decomposer, border_dist_val=bdist_val
            )

            if feats["tissue_frac"] < 0.08:
                continue

            if plabel == 1 and lcat == "micro":
                sw = 2.5
            elif plabel == 1 and ptype == "pos_boundary":
                sw = 1.75
            elif plabel == 1:
                sw = 1.25
            elif ptype == "neg_same_slide":
                sw = 1.2
            else:
                sw = 1.0

            pname = f"{sid}_s2_{idx:04d}"
            img_rel = f"stage2_hr_patches/{pname}.jpg"
            cv2.imwrite(
                str(WORKING_DIR / img_rel),
                cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), 95],
            )

            s2_records.append(
                {
                    "patch_id": pname,
                    "slide_id": sid,
                    "split": "train",
                    "center_id": center_id,
                    "annotation_status": ann_status,
                    "label": int(plabel),
                    "patch_type": ptype,
                    "lesion_category": lcat,
                    "sample_weight": sw,
                    "x_lvl": x2,
                    "y_lvl": y2,
                    "level_idx": s2_lvl,
                    "x0": int(round(cx0)),
                    "y0": int(round(cy0)),
                    "img_path": img_rel,
                    **feats,
                }
            )

    return sid, s1_records, s2_records


t_s = time.time()
stage1_all_rows = []
stage2_all_rows = []
extract_failures = []
train_records_list = train_df.to_dict("records")

with ThreadPoolExecutor(max_workers=MAX_WORKERS_EXTRACT) as ex:
    futs = {
        ex.submit(extract_dual_scale_for_train_slide, r): r["slide_id"]
        for r in train_records_list
    }
    completed = 0
    for fut in as_completed(futs):
        sid = futs[fut]
        try:
            _, s1_recs, s2_recs = fut.result()
            stage1_all_rows.extend(s1_recs)
            stage2_all_rows.extend(s2_recs)
        except Exception as e:
            extract_failures.append((sid, str(e)))
        completed += 1
        if completed % 54 == 0 or completed == len(train_records_list):
            print(
                f"[Step 1] Extracted {completed}/{len(train_records_list)} train slides "
                f"({time.time()-t_s:.1f}s) | Stage1 tiles={len(stage1_all_rows)} | Stage2 patches={len(stage2_all_rows)}"
            )

for sid, err in list(extract_failures):
    rec = next(r for r in train_records_list if r["slide_id"] == sid)
    _, s1_recs, s2_recs = extract_dual_scale_for_train_slide(rec)
    stage1_all_rows.extend(s1_recs)
    stage2_all_rows.extend(s2_recs)
    extract_failures.remove((sid, err))

assert (
    len(extract_failures) == 0
), f"Unresolved slide extraction failures: {extract_failures}"

# Release train-only mask caches now that tile/patch extraction is complete
slide_tissue_mask_cache.clear()
slide_border_dist_cache.clear()
gc.collect()

# Feature Scaling Statistics (Fitted ONLY on split=train) & Manifest Export
stage1_train_df = (
    pd.DataFrame(stage1_all_rows).sort_values("tile_id").reset_index(drop=True)
)
stage2_train_df = (
    pd.DataFrame(stage2_all_rows).sort_values("patch_id").reset_index(drop=True)
)

feature_scaler_stats = {}
for name, df_feat in [("stage1", stage1_train_df), ("stage2", stage2_train_df)]:
    stats = {}
    for col in FEATURE_COLS:
        mu = float(df_feat[col].mean())
        sd = float(df_feat[col].std()) + 1e-6
        stats[col] = {"mean": mu, "std": sd}
        df_feat[f"{col}_z"] = np.round((df_feat[col] - mu) / sd, 4)
    feature_scaler_stats[name] = stats

with open(WORKING_DIR / "train_feature_scaler.json", "w") as f:
    json.dump(feature_scaler_stats, f, indent=2)

stage1_train_df.to_csv(WORKING_DIR / "stage1_train_manifest.csv", index=False)
stage2_train_df.to_csv(WORKING_DIR / "stage2_train_manifest.csv", index=False)
val_df.to_csv(WORKING_DIR / "val_slides.csv", index=False)
test_df.to_csv(WORKING_DIR / "test_slides.csv", index=False)

# Strict Leakage & Integrity Audit
train_sids = set(train_df["slide_id"])
val_sids = set(val_df["slide_id"])
test_sids = set(test_df["slide_id"])
assert set(stage1_train_df["slide_id"]).issubset(
    train_sids
), "LEAKAGE: Non-train slide in Stage-1!"
assert set(stage2_train_df["slide_id"]).issubset(
    train_sids
), "LEAKAGE: Non-train slide in Stage-2!"
assert (
    len(train_sids & val_sids) == 0 and len(train_sids & test_sids) == 0
), "Split overlap detected!"
assert (
    stage2_train_df.loc[stage2_train_df["annotation_status"] == "partial", "label"] == 1
).all(), "Noise error: Negative patch sampled from partial-annotation slide!"

print(
    f"[Step 1] COMPLETE in {time.time()-t0_global:.1f}s | "
    f"Stage-1: {len(stage1_train_df)} tiles (pos={(stage1_train_df['has_tumor']==1).sum()}, "
    f"micro={(stage1_train_df['has_micro']==1).sum()}) | "
    f"Stage-2: {len(stage2_train_df)} 20x patches (pos={(stage2_train_df['label']==1).sum()}, "
    f"neg={(stage2_train_df['label']==0).sum()}) | Zero leakage verified."
)

# =============================================================================
# 5. STEP 2: Instantiate Stage-1 & Stage-2 Models, Losses, Optimizers & Verify
# =============================================================================
stage1_model = Stage1DualHeadUNetFPN(
    pretrained=True,
    fpn_dim=128,
    num_tab_features=NUM_TAB_FEATURES,
    decoder_dropout=0.15,
    head_dropout=0.25,
).to(DEVICE)

stage1_criterion = IgnoreAwareFROCDetectionLoss(
    focal_alpha=0.75,
    focal_gamma=2.0,
    tversky_alpha=0.35,
    tversky_beta=0.65,
    focal_weight=1.0,
    tversky_weight=1.0,
    tile_bce_weight=0.35,
    ignore_index=255,
)

stage1_optimizer = build_differential_adamw(
    stage1_model,
    backbone_lr=1.5e-4,
    head_lr=6.0e-4,
    weight_decay=1e-2,
)
stage1_scheduler = build_cosine_warmup_scheduler(
    stage1_optimizer,
    total_epochs=STAGE1_EPOCHS,
    warmup_epochs=2,
    min_lr_ratio=0.02,
)

stage2_model = Stage2CellularVerifier(
    pretrained=True,
    num_tab_features=NUM_TAB_FEATURES,
    embed_dim=256,
    drop_rate=0.30,
    drop_path_rate=0.15,
).to(DEVICE)

stage2_criterion = SampleWeightedFocalBCELoss(
    alpha=0.55,
    gamma=1.5,
    label_smoothing=0.02,
)

stage2_optimizer = build_differential_adamw(
    stage2_model,
    backbone_lr=1.5e-4,
    head_lr=5.0e-4,
    weight_decay=1e-2,
)
stage2_scheduler = build_cosine_warmup_scheduler(
    stage2_optimizer,
    total_epochs=STAGE2_EPOCHS,
    warmup_epochs=2,
    min_lr_ratio=0.02,
)

# Dry-Run Architectural Integrity & Ignore-Mask Gradient Verification
stage1_model.train()
_x1 = torch.randn(2, 3, STAGE1_TILE_SIZE, STAGE1_TILE_SIZE, device=DEVICE)
_t1 = torch.randn(2, NUM_TAB_FEATURES, device=DEVICE)
_m1 = torch.zeros(
    2, STAGE1_MASK_SIZE, STAGE1_MASK_SIZE, dtype=torch.long, device=DEVICE
)
_m1[0, 60:76, 60:76] = 1
_m1[0, 128:, :] = 255
_y1 = torch.tensor([1.0, 0.0], device=DEVICE)
_w1 = torch.tensor([3.0, 1.0], device=DEVICE)

_out1 = stage1_model(_x1, _t1)
assert _out1["seg_logits"].shape == (2, 1, STAGE1_MASK_SIZE, STAGE1_MASK_SIZE)
assert _out1["tile_logit"].shape == (2, 1)
_loss1, _ = stage1_criterion(_out1, _m1, tile_targets=_y1, sample_weights=_w1)
assert torch.isfinite(_loss1)
stage1_optimizer.zero_grad(set_to_none=True)
_loss1.backward()
assert any(
    p.grad is not None and torch.isfinite(p.grad).all()
    for p in stage1_model.parameters()
)
stage1_optimizer.zero_grad(set_to_none=True)

stage2_model.train()
_x2 = torch.randn(4, 3, STAGE2_PATCH_SIZE, STAGE2_PATCH_SIZE, device=DEVICE)
_t2 = torch.randn(4, NUM_TAB_FEATURES, device=DEVICE)
_y2 = torch.tensor([1.0, 1.0, 0.0, 0.0], device=DEVICE)
_w2 = torch.tensor([2.5, 1.25, 1.2, 1.0], device=DEVICE)

_out2 = stage2_model(_x2, _t2)
assert _out2["logit"].shape == (4, 1)
_loss2 = stage2_criterion(_out2, _y2, sample_weights=_w2)
assert torch.isfinite(_loss2)
stage2_optimizer.zero_grad(set_to_none=True)
_loss2.backward()
assert any(
    p.grad is not None and torch.isfinite(p.grad).all()
    for p in stage2_model.parameters()
)
stage2_optimizer.zero_grad(set_to_none=True)

_dry_l1 = float(_loss1.item())
_dry_l2 = float(_loss2.item())
del _x1, _t1, _m1, _y1, _w1, _out1, _loss1, _x2, _t2, _y2, _w2, _out2, _loss2
if USE_CUDA:
    torch.cuda.empty_cache()

s1_params = sum(p.numel() for p in stage1_model.parameters())
s2_params = sum(p.numel() for p in stage2_model.parameters())

model_design_spec = {
    "device": str(DEVICE),
    "stage1": {
        "architecture": "Stage1DualHeadUNetFPN",
        "pretrained_backbone": stage1_model.backbone_name,
        "pretraining_dataset": "ImageNet-22k/1k (natural images via timm)",
        "camelyon16_overlap": "None (0% overlap with CAMELYON16 pathology slides)",
        "input_shape": [3, STAGE1_TILE_SIZE, STAGE1_TILE_SIZE],
        "tabular_features": FEATURE_COLS,
        "output_seg_shape": [1, STAGE1_MASK_SIZE, STAGE1_MASK_SIZE],
        "output_tile_shape": [1],
        "num_params": int(s1_params),
        "loss": "IgnoreAwareFROCDetectionLoss(focal_alpha=0.75, focal_gamma=2.0, tversky_alpha=0.35, tversky_beta=0.65, tile_bce_weight=0.35, ignore_index=255)",
        "optimizer": "AdamW(backbone_lr=1.5e-4, head_lr=6.0e-4, weight_decay=1e-2)",
        "scheduler": f"CosineWarmup(total_epochs={STAGE1_EPOCHS}, warmup_epochs=2)",
    },
    "stage2": {
        "architecture": "Stage2CellularVerifier",
        "pretrained_backbone": stage2_model.backbone_name,
        "pretraining_dataset": "ImageNet-21k/1k (natural images via timm)",
        "camelyon16_overlap": "None (0% overlap with CAMELYON16 pathology slides)",
        "input_shape": [3, STAGE2_PATCH_SIZE, STAGE2_PATCH_SIZE],
        "tabular_features": FEATURE_COLS,
        "output_shape": [1],
        "num_params": int(s2_params),
        "loss": "SampleWeightedFocalBCELoss(alpha=0.55, gamma=1.5, label_smoothing=0.02)",
        "optimizer": "AdamW(backbone_lr=1.5e-4, head_lr=5.0e-4, weight_decay=1e-2)",
        "scheduler": f"CosineWarmup(total_epochs={STAGE2_EPOCHS}, warmup_epochs=2)",
    },
}

with open(WORKING_DIR / "model_design_spec.json", "w") as f:
    json.dump(model_design_spec, f, indent=2)

print(
    f"[Step 2] Model design verified on {DEVICE} | "
    f"Stage-1: {stage1_model.backbone_name} ({s1_params/1e6:.2f}M params, dry_loss={_dry_l1:.4f}) | "
    f"Stage-2: {stage2_model.backbone_name} ({s2_params/1e6:.2f}M params, dry_loss={_dry_l2:.4f}) | "
    f"Pretrained overlap with CAMELYON16: None."
)

# =============================================================================
# 6. STEP 3: Training (Strictly on split=train), Validation FROC & Test Inference
# =============================================================================
t0_step3 = time.time()


def _resolve_encoder_norm(encoder):
    """Resolve pretrained backbone normalization mean/std from timm config."""
    try:
        cfg = timm.data.resolve_model_data_config(encoder)
        mean = tuple(float(x) for x in cfg.get("mean", (0.485, 0.456, 0.406)))
        std = tuple(float(x) for x in cfg.get("std", (0.229, 0.224, 0.225)))
        if len(mean) == 3 and len(std) == 3:
            return mean, std
    except Exception:
        pass
    return (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


S1_MEAN, S1_STD = _resolve_encoder_norm(stage1_model.encoder)
S2_MEAN, S2_STD = _resolve_encoder_norm(stage2_model.encoder)
print(
    f"[Step 3] Runtime ready | device={DEVICE} | amp={AMP_DTYPE} | "
    f"S1 norm={S1_MEAN}/{S1_STD} | S2 norm={S2_MEAN}/{S2_STD}"
)

# Slide-Disjoint Internal Monitor Split STRICTLY Inside split=train
clean_train_slides = train_df[train_df["annotation_status"] != "partial"].reset_index(
    drop=True
)
partial_train_slides = train_df[train_df["annotation_status"] == "partial"].reset_index(
    drop=True
)

strat_key = (
    clean_train_slides["center_id"].astype(str)
    + "_"
    + clean_train_slides["tumor_type"].astype(str)
)
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=SEED)
tr_idx, iv_idx = next(sss.split(clean_train_slides, strat_key))

internal_train_sids = set(clean_train_slides.iloc[tr_idx]["slide_id"]).union(
    set(partial_train_slides["slide_id"])
)
internal_val_sids = set(clean_train_slides.iloc[iv_idx]["slide_id"])

assert len(internal_train_sids & internal_val_sids) == 0
assert internal_train_sids.issubset(set(train_df["slide_id"]))
assert internal_val_sids.issubset(set(train_df["slide_id"]))
assert len(internal_val_sids & set(val_df["slide_id"])) == 0

s1_tr_df = stage1_train_df[
    stage1_train_df["slide_id"].isin(internal_train_sids)
].reset_index(drop=True)
s1_iv_df = stage1_train_df[
    stage1_train_df["slide_id"].isin(internal_val_sids)
].reset_index(drop=True)
s2_tr_df = stage2_train_df[
    stage2_train_df["slide_id"].isin(internal_train_sids)
].reset_index(drop=True)
s2_iv_df = stage2_train_df[
    stage2_train_df["slide_id"].isin(internal_val_sids)
].reset_index(drop=True)

print(
    f"[Step 3] Internal slide-disjoint split (inside split=train) | "
    f"train_slides={len(internal_train_sids)} | monitor_slides={len(internal_val_sids)} | "
    f"S1={len(s1_tr_df)}/{len(s1_iv_df)} | S2={len(s2_tr_df)}/{len(s2_iv_df)}"
)


def _worker_init_fn(worker_id):
    np.random.seed((SEED + worker_id * 1009) % (2**32 - 1))


def _apply_d4_symmetry(img, mask=None, rng=None):
    """Exact dihedral D4 augmentation (90-deg rotations + flips) for pathology tiles."""
    k = int(rng.randint(0, 4))
    if k > 0:
        img = np.rot90(img, k)
        if mask is not None:
            mask = np.rot90(mask, k)
    if rng.rand() < 0.5:
        img = np.fliplr(img)
        if mask is not None:
            mask = np.fliplr(mask)
    if rng.rand() < 0.5:
        img = np.flipud(img)
        if mask is not None:
            mask = np.flipud(mask)
    img = np.ascontiguousarray(img)
    if mask is not None:
        mask = np.ascontiguousarray(mask)
    return img, mask


def _apply_pathology_photometric(img, decomposer, rng, he_prob=0.65, cutout_prob=0.0):
    """H&E optical-density stain perturbation + scanner brightness/blur jitter."""
    if rng.rand() < he_prob:
        img = decomposer.augment_he(img, rng=rng, alpha_range=0.18, beta_range=0.05)
    if rng.rand() < 0.50:
        alpha = float(rng.uniform(0.88, 1.12))
        beta = float(rng.uniform(-12.0, 12.0))
        img = np.clip(img.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(
            np.uint8
        )
    if rng.rand() < 0.15:
        img = cv2.GaussianBlur(img, (3, 3), sigmaX=float(rng.uniform(0.3, 0.9)))
    if cutout_prob > 0.0 and rng.rand() < cutout_prob:
        h, w = img.shape[:2]
        ch = int(rng.randint(max(12, h // 10), max(16, h // 5)))
        cw = int(rng.randint(max(12, w // 10), max(16, w // 5)))
        y0 = int(rng.randint(0, max(1, h - ch)))
        x0 = int(rng.randint(0, max(1, w - cw)))
        img = img.copy()
        img[y0 : y0 + ch, x0 : x0 + cw] = int(rng.randint(215, 248))
    return img


def _normalize_img_to_tensor(img_rgb, mean, std):
    arr = img_rgb.astype(np.float32) * (1.0 / 255.0)
    arr = (arr - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    return torch.from_numpy(np.transpose(arr, (2, 0, 1)).copy())


class Stage1TileDataset(Dataset):
    """Dataset for Stage-1 dense 512x512 Level-3 lesion segmentation tiles."""

    def __init__(self, df, working_dir, mean, std, decomposer, is_train=True):
        self.img_paths = [str(working_dir / p) for p in df["img_path"].tolist()]
        self.mask_paths = [str(working_dir / p) for p in df["mask_path"].tolist()]
        self.tab_feats = df[Z_FEATURE_COLS].values.astype(np.float32)
        self.tile_targets = df["has_tumor"].values.astype(np.float32)
        self.sample_weights = df["sample_weight"].values.astype(np.float32)
        self.mean = mean
        self.std = std
        self.decomposer = decomposer
        self.is_train = bool(is_train)

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        bgr = cv2.imread(self.img_paths[idx], cv2.IMREAD_COLOR)
        if bgr is None:
            rgb = np.full((STAGE1_TILE_SIZE, STAGE1_TILE_SIZE, 3), 245, dtype=np.uint8)
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)
        if mask is None:
            mask = np.zeros((STAGE1_MASK_SIZE, STAGE1_MASK_SIZE), dtype=np.uint8)

        tab = self.tab_feats[idx].copy()
        if self.is_train:
            rng = np.random
            rgb, mask = _apply_d4_symmetry(rgb, mask, rng=rng)
            rgb = _apply_pathology_photometric(
                rgb, self.decomposer, rng=rng, he_prob=0.65, cutout_prob=0.0
            )
            if rng.rand() < 0.10:
                tab[:] = 0.0
            else:
                tab = tab + rng.normal(0.0, 0.05, size=tab.shape).astype(np.float32)

        x = _normalize_img_to_tensor(rgb, self.mean, self.std)
        m = torch.from_numpy(mask.astype(np.int64))
        t = torch.from_numpy(np.clip(tab, -6.0, 6.0))
        y = torch.tensor(self.tile_targets[idx], dtype=torch.float32)
        w = torch.tensor(self.sample_weights[idx], dtype=torch.float32)
        return x, t, m, y, w


class Stage2PatchDataset(Dataset):
    """Dataset for Stage-2 high-resolution 256x256 20x cellular verifier patches."""

    def __init__(self, df, working_dir, mean, std, decomposer, is_train=True):
        self.img_paths = [str(working_dir / p) for p in df["img_path"].tolist()]
        self.tab_feats = df[Z_FEATURE_COLS].values.astype(np.float32)
        self.labels = df["label"].values.astype(np.float32)
        self.sample_weights = df["sample_weight"].values.astype(np.float32)
        self.mean = mean
        self.std = std
        self.decomposer = decomposer
        self.is_train = bool(is_train)

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        bgr = cv2.imread(self.img_paths[idx], cv2.IMREAD_COLOR)
        if bgr is None:
            rgb = np.full(
                (STAGE2_PATCH_SIZE, STAGE2_PATCH_SIZE, 3), 245, dtype=np.uint8
            )
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        tab = self.tab_feats[idx].copy()
        if self.is_train:
            rng = np.random
            rgb, _ = _apply_d4_symmetry(rgb, None, rng=rng)
            rgb = _apply_pathology_photometric(
                rgb, self.decomposer, rng=rng, he_prob=0.70, cutout_prob=0.20
            )
            if rng.rand() < 0.10:
                tab[:] = 0.0
            else:
                tab = tab + rng.normal(0.0, 0.05, size=tab.shape).astype(np.float32)

        x = _normalize_img_to_tensor(rgb, self.mean, self.std)
        t = torch.from_numpy(np.clip(tab, -6.0, 6.0))
        y = torch.tensor(self.labels[idx], dtype=torch.float32)
        w = torch.tensor(self.sample_weights[idx], dtype=torch.float32)
        return x, t, y, w


# -----------------------------------------------------------------------------
# Train Stage-1 Model (Dense 5x Lesion Segmentation + Auxiliary Tile Head)
# -----------------------------------------------------------------------------
S1_BATCH_SIZE = 16
S1_NUM_WORKERS = 6
S1_BEST_PATH = WORKING_DIR / "stage1_best.pt"

s1_tr_ds = Stage1TileDataset(
    s1_tr_df, WORKING_DIR, S1_MEAN, S1_STD, stain_decomposer, is_train=True
)
s1_iv_ds = Stage1TileDataset(
    s1_iv_df, WORKING_DIR, S1_MEAN, S1_STD, stain_decomposer, is_train=False
)

s1_sampler_weights = np.sqrt(
    np.clip(s1_tr_df["sample_weight"].values.astype(np.float64), 1.0, 3.0)
)
s1_sampler = WeightedRandomSampler(
    weights=torch.from_numpy(s1_sampler_weights),
    num_samples=len(s1_tr_ds),
    replacement=True,
)

s1_tr_loader = DataLoader(
    s1_tr_ds,
    batch_size=S1_BATCH_SIZE,
    sampler=s1_sampler,
    num_workers=S1_NUM_WORKERS,
    pin_memory=USE_CUDA,
    drop_last=True,
    persistent_workers=(S1_NUM_WORKERS > 0),
    worker_init_fn=_worker_init_fn,
)
s1_iv_loader = DataLoader(
    s1_iv_ds,
    batch_size=S1_BATCH_SIZE * 2,
    shuffle=False,
    num_workers=S1_NUM_WORKERS,
    pin_memory=USE_CUDA,
    persistent_workers=(S1_NUM_WORKERS > 0),
)


@torch.no_grad()
def evaluate_stage1_internal(model, loader):
    """Evaluate Stage-1 on slide-disjoint internal monitor set."""
    model.eval()
    total_loss = 0.0
    n_samples = 0
    tp_sum = 0.0
    fp_sum = 0.0
    fn_sum = 0.0
    all_tile_y = []
    all_tile_p = []

    for x, tab, mask, y_tile, sw in loader:
        x = x.to(DEVICE, non_blocking=True)
        tab = tab.to(DEVICE, non_blocking=True)
        mask = mask.to(DEVICE, non_blocking=True)
        y_tile = y_tile.to(DEVICE, non_blocking=True)
        sw = sw.to(DEVICE, non_blocking=True)

        with torch.amp.autocast(AMP_DEVICE_TYPE, dtype=AMP_DTYPE, enabled=USE_CUDA):
            out = model(x, tab)
            loss, _ = stage1_criterion(
                out, mask, tile_targets=y_tile, sample_weights=sw
            )

        bs = x.shape[0]
        total_loss += float(loss.item()) * bs
        n_samples += bs

        seg_probs = torch.sigmoid(out["seg_logits"].squeeze(1).float())
        valid = mask != 255
        pred_bin = (seg_probs >= 0.45) & valid
        tgt_bin = (mask == 1) & valid

        tp_sum += float((pred_bin & tgt_bin).sum().item())
        fp_sum += float((pred_bin & (~tgt_bin) & valid).sum().item())
        fn_sum += float(((~pred_bin) & tgt_bin).sum().item())

        tile_p = torch.sigmoid(out["tile_logit"].squeeze(1).float())
        seg_max = seg_probs.flatten(1).max(dim=1).values
        comb_p = 0.5 * tile_p + 0.5 * seg_max
        all_tile_y.append(y_tile.cpu().numpy())
        all_tile_p.append(comb_p.cpu().numpy())

    val_loss = total_loss / max(1, n_samples)
    val_dice = (2.0 * tp_sum + 1.0) / (2.0 * tp_sum + fp_sum + fn_sum + 1.0)
    y_arr = np.concatenate(all_tile_y)
    p_arr = np.concatenate(all_tile_p)
    val_auc = float(roc_auc_score(y_arr, p_arr)) if len(np.unique(y_arr)) > 1 else 0.5
    score = 0.60 * val_dice + 0.40 * val_auc
    return val_loss, val_dice, val_auc, score


stage1_ema = ModelEMA(stage1_model, decay=0.992)
s1_scaler = torch.amp.GradScaler(AMP_DEVICE_TYPE, enabled=USE_GRAD_SCALER)
s1_best_score = -1.0
s1_no_improve = 0
s1_global_step = 0
S1_PATIENCE = 3

print(
    f"[Step 3] Training Stage-1 ({stage1_model.backbone_name}) for up to {STAGE1_EPOCHS} epochs..."
)
for epoch in range(STAGE1_EPOCHS):
    t_ep = time.time()
    stage1_model.train()
    tr_loss_sum = 0.0
    tr_n = 0

    for x, tab, mask, y_tile, sw in s1_tr_loader:
        x = x.to(DEVICE, non_blocking=True)
        tab = tab.to(DEVICE, non_blocking=True)
        mask = mask.to(DEVICE, non_blocking=True)
        y_tile = y_tile.to(DEVICE, non_blocking=True)
        sw = sw.to(DEVICE, non_blocking=True)

        stage1_optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(AMP_DEVICE_TYPE, dtype=AMP_DTYPE, enabled=USE_CUDA):
            out = stage1_model(x, tab)
            loss, _ = stage1_criterion(
                out, mask, tile_targets=y_tile, sample_weights=sw
            )

        if USE_GRAD_SCALER:
            s1_scaler.scale(loss).backward()
            s1_scaler.unscale_(stage1_optimizer)
            torch.nn.utils.clip_grad_norm_(stage1_model.parameters(), max_norm=2.0)
            s1_scaler.step(stage1_optimizer)
            s1_scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(stage1_model.parameters(), max_norm=2.0)
            stage1_optimizer.step()

        s1_global_step += 1
        stage1_ema.decay = min(0.992, (1.0 + s1_global_step) / (10.0 + s1_global_step))
        stage1_ema.update(stage1_model)

        bs = x.shape[0]
        tr_loss_sum += float(loss.item()) * bs
        tr_n += bs

    stage1_scheduler.step()
    tr_loss = tr_loss_sum / max(1, tr_n)

    r_loss, r_dice, r_auc, r_score = evaluate_stage1_internal(
        stage1_model, s1_iv_loader
    )
    if epoch >= 2:
        e_loss, e_dice, e_auc, e_score = evaluate_stage1_internal(
            stage1_ema.ema, s1_iv_loader
        )
    else:
        e_loss, e_dice, e_auc, e_score = r_loss, r_dice, r_auc, -1.0

    if e_score >= r_score:
        cur_score, cur_dice, cur_auc, cur_loss, cur_tag = (
            e_score,
            e_dice,
            e_auc,
            e_loss,
            "ema",
        )
        cur_state = stage1_ema.ema.state_dict()
    else:
        cur_score, cur_dice, cur_auc, cur_loss, cur_tag = (
            r_score,
            r_dice,
            r_auc,
            r_loss,
            "raw",
        )
        cur_state = stage1_model.state_dict()

    improved = ""
    if cur_score > s1_best_score + 1e-4:
        s1_best_score = cur_score
        s1_no_improve = 0
        torch.save(cur_state, S1_BEST_PATH)
        improved = " *"
    else:
        s1_no_improve += 1

    lr_now = stage1_optimizer.param_groups[0]["lr"]
    print(
        f"[Stage-1 Ep {epoch+1:02d}/{STAGE1_EPOCHS}] lr={lr_now:.2e} | "
        f"tr_loss={tr_loss:.4f} | iv_loss={cur_loss:.4f} | iv_dice={cur_dice:.4f} | "
        f"iv_auc={cur_auc:.4f} | iv_score={cur_score:.4f} ({cur_tag}) | {time.time()-t_ep:.1f}s{improved}"
    )

    if epoch >= 5 and s1_no_improve >= S1_PATIENCE:
        print(f"[Stage-1] Early stopping triggered at epoch {epoch+1}.")
        break

stage1_model.load_state_dict(torch.load(S1_BEST_PATH, map_location=DEVICE))
stage1_model.eval()
del stage1_ema, s1_tr_loader, s1_iv_loader, s1_tr_ds, s1_iv_ds
if USE_CUDA:
    torch.cuda.empty_cache()

# -----------------------------------------------------------------------------
# Train Stage-2 Model (High-Resolution 20x Cellular Malignancy Verifier)
# -----------------------------------------------------------------------------
S2_BATCH_SIZE = 64
S2_NUM_WORKERS = 6
S2_BEST_PATH = WORKING_DIR / "stage2_best.pt"

s2_tr_ds = Stage2PatchDataset(
    s2_tr_df, WORKING_DIR, S2_MEAN, S2_STD, stain_decomposer, is_train=True
)
s2_iv_ds = Stage2PatchDataset(
    s2_iv_df, WORKING_DIR, S2_MEAN, S2_STD, stain_decomposer, is_train=False
)

s2_sampler_weights = np.sqrt(
    np.clip(s2_tr_df["sample_weight"].values.astype(np.float64), 1.0, 2.5)
)
s2_sampler = WeightedRandomSampler(
    weights=torch.from_numpy(s2_sampler_weights),
    num_samples=len(s2_tr_ds),
    replacement=True,
)

s2_tr_loader = DataLoader(
    s2_tr_ds,
    batch_size=S2_BATCH_SIZE,
    sampler=s2_sampler,
    num_workers=S2_NUM_WORKERS,
    pin_memory=USE_CUDA,
    drop_last=True,
    persistent_workers=(S2_NUM_WORKERS > 0),
    worker_init_fn=_worker_init_fn,
)
s2_iv_loader = DataLoader(
    s2_iv_ds,
    batch_size=S2_BATCH_SIZE * 2,
    shuffle=False,
    num_workers=S2_NUM_WORKERS,
    pin_memory=USE_CUDA,
    persistent_workers=(S2_NUM_WORKERS > 0),
)


@torch.no_grad()
def evaluate_stage2_internal(model, loader):
    """Evaluate Stage-2 cellular verifier on slide-disjoint internal monitor patches."""
    model.eval()
    total_loss = 0.0
    n_samples = 0
    all_y = []
    all_p = []

    for x, tab, y, sw in loader:
        x = x.to(DEVICE, non_blocking=True)
        tab = tab.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)
        sw = sw.to(DEVICE, non_blocking=True)

        with torch.amp.autocast(AMP_DEVICE_TYPE, dtype=AMP_DTYPE, enabled=USE_CUDA):
            out = model(x, tab)
            loss = stage2_criterion(out, y, sample_weights=sw)

        bs = x.shape[0]
        total_loss += float(loss.item()) * bs
        n_samples += bs

        probs = torch.sigmoid(out["logit"].squeeze(1).float())
        all_y.append(y.cpu().numpy())
        all_p.append(probs.cpu().numpy())

    val_loss = total_loss / max(1, n_samples)
    y_arr = np.concatenate(all_y)
    p_arr = np.concatenate(all_p)
    if len(np.unique(y_arr)) > 1:
        val_auc = float(roc_auc_score(y_arr, p_arr))
        val_ap = float(average_precision_score(y_arr, p_arr))
    else:
        val_auc, val_ap = 0.5, 0.5
    score = 0.50 * val_auc + 0.50 * val_ap
    return val_loss, val_auc, val_ap, score


stage2_ema = ModelEMA(stage2_model, decay=0.994)
s2_scaler = torch.amp.GradScaler(AMP_DEVICE_TYPE, enabled=USE_GRAD_SCALER)
s2_best_score = -1.0
s2_no_improve = 0
s2_global_step = 0
S2_PATIENCE = 3

print(
    f"[Step 3] Training Stage-2 ({stage2_model.backbone_name}) for up to {STAGE2_EPOCHS} epochs..."
)
for epoch in range(STAGE2_EPOCHS):
    t_ep = time.time()
    stage2_model.train()
    tr_loss_sum = 0.0
    tr_n = 0

    for x, tab, y, sw in s2_tr_loader:
        x = x.to(DEVICE, non_blocking=True)
        tab = tab.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)
        sw = sw.to(DEVICE, non_blocking=True)

        stage2_optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(AMP_DEVICE_TYPE, dtype=AMP_DTYPE, enabled=USE_CUDA):
            out = stage2_model(x, tab)
            loss = stage2_criterion(out, y, sample_weights=sw)

        if USE_GRAD_SCALER:
            s2_scaler.scale(loss).backward()
            s2_scaler.unscale_(stage2_optimizer)
            torch.nn.utils.clip_grad_norm_(stage2_model.parameters(), max_norm=2.0)
            s2_scaler.step(stage2_optimizer)
            s2_scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(stage2_model.parameters(), max_norm=2.0)
            stage2_optimizer.step()

        s2_global_step += 1
        stage2_ema.decay = min(0.994, (1.0 + s2_global_step) / (10.0 + s2_global_step))
        stage2_ema.update(stage2_model)

        bs = x.shape[0]
        tr_loss_sum += float(loss.item()) * bs
        tr_n += bs

    stage2_scheduler.step()
    tr_loss = tr_loss_sum / max(1, tr_n)

    r_loss, r_auc, r_ap, r_score = evaluate_stage2_internal(stage2_model, s2_iv_loader)
    if epoch >= 2:
        e_loss, e_auc, e_ap, e_score = evaluate_stage2_internal(
            stage2_ema.ema, s2_iv_loader
        )
    else:
        e_loss, e_auc, e_ap, e_score = r_loss, r_auc, r_ap, -1.0

    if e_score >= r_score:
        cur_score, cur_auc, cur_ap, cur_loss, cur_tag = (
            e_score,
            e_auc,
            e_ap,
            e_loss,
            "ema",
        )
        cur_state = stage2_ema.ema.state_dict()
    else:
        cur_score, cur_auc, cur_ap, cur_loss, cur_tag = (
            r_score,
            r_auc,
            r_ap,
            r_loss,
            "raw",
        )
        cur_state = stage2_model.state_dict()

    improved = ""
    if cur_score > s2_best_score + 1e-4:
        s2_best_score = cur_score
        s2_no_improve = 0
        torch.save(cur_state, S2_BEST_PATH)
        improved = " *"
    else:
        s2_no_improve += 1

    lr_now = stage2_optimizer.param_groups[0]["lr"]
    print(
        f"[Stage-2 Ep {epoch+1:02d}/{STAGE2_EPOCHS}] lr={lr_now:.2e} | "
        f"tr_loss={tr_loss:.4f} | iv_loss={cur_loss:.4f} | iv_auc={cur_auc:.4f} | "
        f"iv_ap={cur_ap:.4f} | iv_score={cur_score:.4f} ({cur_tag}) | {time.time()-t_ep:.1f}s{improved}"
    )

    if epoch >= 4 and s2_no_improve >= S2_PATIENCE:
        print(f"[Stage-2] Early stopping triggered at epoch {epoch+1}.")
        break

stage2_model.load_state_dict(torch.load(S2_BEST_PATH, map_location=DEVICE))
stage2_model.eval()
del stage2_ema, s2_tr_loader, s2_iv_loader, s2_tr_ds, s2_iv_ds
if USE_CUDA:
    torch.cuda.empty_cache()

# =============================================================================
# 7. Unified Dual-Scale Whole-Slide Inference Engine (Identical for Val & Test)
# =============================================================================
MAP_DS = 32.0
S1_INFER_CHUNK = 96
S1_GPU_BS = 32
S2_GPU_BS = 64
PROB_CAND_THRESH = 0.06
MAX_CANDIDATES_PER_SLIDE = 40
INFER_WORKERS = 10

tissue_tiles_by_slide = {
    sid: grp.reset_index(drop=True) for sid, grp in tissue_tiles_df.groupby("slide_id")
}

S1_MEAN_NP = np.array(S1_MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
S1_STD_NP = np.array(S1_STD, dtype=np.float32).reshape(1, 3, 1, 1)
S2_MEAN_NP = np.array(S2_MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
S2_STD_NP = np.array(S2_STD, dtype=np.float32).reshape(1, 3, 1, 1)

_GPU_LOCK = threading.Lock()


def _zscore_features(feats_dict, stage_key):
    stats = feature_scaler_stats[stage_key]
    vec = np.empty(NUM_TAB_FEATURES, dtype=np.float32)
    for i, col in enumerate(FEATURE_COLS):
        mu = float(stats[col]["mean"])
        sd = float(stats[col]["std"])
        vec[i] = float(np.clip((float(feats_dict[col]) - mu) / sd, -6.0, 6.0))
    return vec


def _load_slide_tissue_and_bdist(sid):
    """Reconstruct exact tissue mask and normalized border-distance map from Step-1 PNG."""
    mpath = TISSUE_MASK_DIR / f"{sid}.png"
    raw = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        return np.ones((64, 64), dtype=np.uint8), np.full(
            (64, 64), 0.5, dtype=np.float32
        )
    tmask = (raw > 127).astype(np.uint8)
    if tmask.sum() > 0:
        dist = cv2.distanceTransform(tmask, cv2.DIST_L2, 5)
        d_max = float(np.percentile(dist[tmask > 0], 98)) + 1e-5
        bdist = np.clip(dist / d_max, 0.0, 1.0).astype(np.float32)
    else:
        bdist = np.zeros(tmask.shape, dtype=np.float32)
    return tmask, bdist


@torch.no_grad()
def _run_stage1_gpu_chunk(rgb_list, tab_list):
    """Run Stage-1 dense segmentation model on a chunk of RGB tiles."""
    n = len(rgb_list)
    arr = np.stack(rgb_list, axis=0)
    arr = np.transpose(arr, (0, 3, 1, 2)).astype(np.float32) * (1.0 / 255.0)
    arr = (arr - S1_MEAN_NP) / S1_STD_NP
    tab_arr = np.stack(tab_list, axis=0).astype(np.float32)

    seg_probs_out = np.empty((n, STAGE1_MASK_SIZE, STAGE1_MASK_SIZE), dtype=np.float32)
    tile_probs_out = np.empty((n,), dtype=np.float32)

    with _GPU_LOCK:
        stage1_model.eval()
        for start in range(0, n, S1_GPU_BS):
            end = min(n, start + S1_GPU_BS)
            xb = torch.from_numpy(arr[start:end]).to(DEVICE, non_blocking=True)
            tb = torch.from_numpy(tab_arr[start:end]).to(DEVICE, non_blocking=True)

            with torch.amp.autocast(AMP_DEVICE_TYPE, dtype=AMP_DTYPE, enabled=USE_CUDA):
                out1 = stage1_model(xb, tb)
                sp = torch.sigmoid(out1["seg_logits"].squeeze(1).float())
                tp = torch.sigmoid(out1["tile_logit"].squeeze(1).float())

            seg_probs_out[start:end] = sp.cpu().numpy()
            tile_probs_out[start:end] = tp.cpu().numpy()

    return seg_probs_out, tile_probs_out


@torch.no_grad()
def _run_stage2_gpu_batch(rgb_list, tab_list):
    """Run Stage-2 20x verifier on candidate patches with 4-view D4 TTA."""
    n = len(rgb_list)
    if n == 0:
        return np.zeros((0,), dtype=np.float32)

    arr = np.stack(rgb_list, axis=0)
    arr = np.transpose(arr, (0, 3, 1, 2)).astype(np.float32) * (1.0 / 255.0)
    arr = (arr - S2_MEAN_NP) / S2_STD_NP
    tab_arr = np.stack(tab_list, axis=0).astype(np.float32)
    probs_out = np.empty((n,), dtype=np.float32)

    with _GPU_LOCK:
        stage2_model.eval()
        for start in range(0, n, S2_GPU_BS):
            end = min(n, start + S2_GPU_BS)
            xb = torch.from_numpy(arr[start:end]).to(DEVICE, non_blocking=True)
            tb = torch.from_numpy(tab_arr[start:end]).to(DEVICE, non_blocking=True)

            with torch.amp.autocast(AMP_DEVICE_TYPE, dtype=AMP_DTYPE, enabled=USE_CUDA):
                p0 = torch.sigmoid(stage2_model(xb, tb)["logit"].squeeze(1).float())
                p1 = torch.sigmoid(
                    stage2_model(torch.flip(xb, dims=[3]), tb)["logit"]
                    .squeeze(1)
                    .float()
                )
                p2 = torch.sigmoid(
                    stage2_model(torch.flip(xb, dims=[2]), tb)["logit"]
                    .squeeze(1)
                    .float()
                )
                p3 = torch.sigmoid(
                    stage2_model(torch.rot90(xb, 1, dims=[2, 3]), tb)["logit"]
                    .squeeze(1)
                    .float()
                )
                pm = 0.25 * (p0 + p1 + p2 + p3)

            probs_out[start:end] = pm.cpu().numpy()

    return probs_out


def _extract_candidates_from_heatmap(
    prob_map, tile_prob_map, tissue_mask_thumb, level0_w, level0_h, mpp_x
):
    """Extract physical-scale-aware candidate lesion peaks from the 32x Stage-1 heatmap."""
    map_h, map_w = prob_map.shape
    if prob_map.max() < PROB_CAND_THRESH:
        return []

    tmask_map = cv2.resize(
        tissue_mask_thumb.astype(np.uint8),
        (map_w, map_h),
        interpolation=cv2.INTER_NEAREST,
    )
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    tmask_map = cv2.dilate(tmask_map, k_dil, iterations=1)
    pm = prob_map * tmask_map.astype(np.float32)

    if pm.max() < PROB_CAND_THRESH:
        return []

    pm_smooth = cv2.GaussianBlur(pm, (0, 0), sigmaX=1.5, sigmaY=1.5)
    um_per_px = MAP_DS * float(mpp_x)

    binary = (pm_smooth >= PROB_CAND_THRESH).astype(np.uint8)
    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    sec_nms_px = max(25, int(round(550.0 / max(um_per_px, 1.0))))
    global_nms_px = max(16, int(round(280.0 / max(um_per_px, 1.0))))

    raw_cands = []
    for lbl in range(1, num_cc):
        area_px = int(stats[lbl, cv2.CC_STAT_AREA])
        x0_b = int(stats[lbl, cv2.CC_STAT_LEFT])
        y0_b = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])

        sub_lbl = labels[y0_b : y0_b + bh, x0_b : x0_b + bw] == lbl
        sub_pm = pm_smooth[y0_b : y0_b + bh, x0_b : x0_b + bw]
        vals = sub_pm[sub_lbl]
        comp_max = float(vals.max())

        if comp_max < 0.08:
            continue
        if area_px < 10 and comp_max < 0.22:
            continue

        area_um2 = float(area_px) * (um_per_px**2)
        eq_diam_um = 2.0 * math.sqrt(max(area_um2, 1.0) / math.pi)

        if area_px >= 48:
            core_mask = (
                sub_lbl & (sub_pm >= max(PROB_CAND_THRESH, 0.85 * comp_max))
            ).astype(np.uint8)
            if core_mask.sum() > 0:
                dt = cv2.distanceTransform(core_mask, cv2.DIST_L2, 5)
                dt_norm = dt / (float(dt.max()) + 1e-5)
                score_grid = np.where(core_mask > 0, sub_pm + 0.04 * dt_norm, -1.0)
                flat_idx = int(np.argmax(score_grid))
            else:
                flat_idx = int(np.argmax(np.where(sub_lbl, sub_pm, -1.0)))
        else:
            flat_idx = int(np.argmax(np.where(sub_lbl, sub_pm, -1.0)))

        py_rel, px_rel = divmod(flat_idx, bw)
        py, px = y0_b + py_rel, x0_b + px_rel

        verify_pts = [(px, py)]
        if area_px >= 36:
            ys_c, xs_c = np.where(sub_lbl & (sub_pm >= 0.65 * comp_max))
            if len(ys_c) >= 3:
                order_v = np.argsort(sub_pm[ys_c, xs_c])[::-1]
                min_v_dist = max(4.0, min(18.0, math.sqrt(area_px) * 0.35))
                for oi in order_v:
                    vx = x0_b + int(xs_c[oi])
                    vy = y0_b + int(ys_c[oi])
                    if all(
                        math.hypot(vx - ax, vy - ay) >= min_v_dist
                        for ax, ay in verify_pts
                    ):
                        verify_pts.append((vx, vy))
                        if len(verify_pts) >= 3:
                            break

        wy0, wy1 = max(0, py - 2), min(map_h, py + 3)
        wx0, wx1 = max(0, px - 2), min(map_w, px + 3)
        s1_p90 = float(np.percentile(pm_smooth[wy0:wy1, wx0:wx1], 90))
        s1_tile = float(tile_prob_map[py, px])

        raw_cands.append(
            {
                "mx": px,
                "my": py,
                "s1_peak": comp_max,
                "s1_p90": s1_p90,
                "s1_tile": s1_tile,
                "comp_diam_um": eq_diam_um,
                "comp_area_um2": area_um2,
                "verify_pts": verify_pts,
            }
        )

        if area_px >= 2500 and comp_max >= 0.35:
            local_max = ndimage.maximum_filter(
                np.where(sub_lbl, sub_pm, 0.0), size=sec_nms_px
            )
            sec_mask = sub_lbl & (sub_pm == local_max) & (sub_pm >= 0.35)
            sy_list, sx_list = np.where(sec_mask)
            for sy_r, sx_r in zip(sy_list, sx_list):
                sx_g, sy_g = x0_b + int(sx_r), y0_b + int(sy_r)
                if math.hypot(sx_g - px, sy_g - py) < sec_nms_px * 0.8:
                    continue
                sp_val = float(pm_smooth[sy_g, sx_g])
                raw_cands.append(
                    {
                        "mx": sx_g,
                        "my": sy_g,
                        "s1_peak": sp_val,
                        "s1_p90": sp_val,
                        "s1_tile": float(tile_prob_map[sy_g, sx_g]),
                        "comp_diam_um": eq_diam_um,
                        "comp_area_um2": area_um2,
                        "verify_pts": [(sx_g, sy_g)],
                    }
                )

    raw_cands.sort(key=lambda c: c["s1_peak"], reverse=True)
    kept = []
    for cand in raw_cands:
        if any(
            math.hypot(cand["mx"] - k["mx"], cand["my"] - k["my"]) < global_nms_px
            for k in kept
        ):
            continue
        kept.append(cand)
        if len(kept) >= MAX_CANDIDATES_PER_SLIDE:
            break

    for c in kept:
        c["x0"] = int(np.clip(round((c["mx"] + 0.5) * MAP_DS), 0, level0_w - 1))
        c["y0"] = int(np.clip(round((c["my"] + 0.5) * MAP_DS), 0, level0_h - 1))
        c["verify_pts_l0"] = [
            (
                int(np.clip(round((vx + 0.5) * MAP_DS), 0, level0_w - 1)),
                int(np.clip(round((vy + 0.5) * MAP_DS), 0, level0_h - 1)),
            )
            for (vx, vy) in c["verify_pts"]
        ]
    return kept


def infer_single_slide(sid):
    """
    Complete leak-free dual-scale whole-slide inference for a single slide_id.
    Uses ONLY image pixels, slide geometry, train-fitted stain/feature scalers,
    and trained Stage-1 & Stage-2 model weights. Identical for validation and test.
    """
    meta = slide_meta_map[sid]
    lvls = slide_levels_map[sid]
    level0_w = int(meta["level0_w"])
    level0_h = int(meta["level0_h"])
    mpp_x = float(meta["mpp_x"])

    s1_info = lvls[int(meta["stage1_lvl"])]
    s2_info = lvls[int(meta["stage2_lvl"])]
    s1_lvl = int(s1_info["level_idx"])
    s1_sx, s1_sy = float(s1_info["downsample_x"]), float(s1_info["downsample_y"])
    s1_tw, s1_th = max(1, int(s1_info["tile_w"])), max(1, int(s1_info["tile_h"]))

    s2_lvl = int(s2_info["level_idx"])
    s2_w, s2_h = int(s2_info["width"]), int(s2_info["height"])
    s2_sx, s2_sy = float(s2_info["downsample_x"]), float(s2_info["downsample_y"])
    s2_tw, s2_th = max(1, int(s2_info["tile_w"])), max(1, int(s2_info["tile_h"]))

    tiles_df = tissue_tiles_by_slide.get(sid, None)
    if tiles_df is None or len(tiles_df) == 0:
        return sid, []

    tmask_thumb, bdist_thumb = _load_slide_tissue_and_bdist(sid)

    tiles_sorted = tiles_df.assign(
        _tr=tiles_df["y_lvl"] // s1_th, _tc=tiles_df["x_lvl"] // s1_tw
    ).sort_values(["_tr", "_tc"])

    map_w = max(1, int(math.ceil(level0_w / MAP_DS)))
    map_h = max(1, int(math.ceil(level0_h / MAP_DS)))
    prob_map = np.zeros((map_h, map_w), dtype=np.float32)
    tile_prob_map = np.zeros((map_h, map_w), dtype=np.float32)

    tile_coords = list(
        zip(
            tiles_sorted["x_lvl"].astype(int).tolist(),
            tiles_sorted["y_lvl"].astype(int).tolist(),
        )
    )

    with RemoteWSIReader(
        meta["image_uri"], file_size=int(meta["image_size_bytes"]), tile_cache_size=128
    ) as reader:
        for start in range(0, len(tile_coords), S1_INFER_CHUNK):
            chunk_coords = tile_coords[start : start + S1_INFER_CHUNK]
            reader.prefetch_regions(
                s1_lvl,
                [(xl, yl, STAGE1_TILE_SIZE, STAGE1_TILE_SIZE) for xl, yl in chunk_coords],
            )
            rgb_list = []
            tab_list = []

            for xl, yl in chunk_coords:
                rgb = reader.read_region_level(
                    s1_lvl, xl, yl, STAGE1_TILE_SIZE, STAGE1_TILE_SIZE
                )
                cx0 = (xl + STAGE1_TILE_SIZE * 0.5) * s1_sx
                cy0 = (yl + STAGE1_TILE_SIZE * 0.5) * s1_sy
                bd = _lookup_border_dist(bdist_thumb, cx0, cy0, level0_w, level0_h)
                feats = compute_patch_stain_features(
                    rgb, stain_decomposer, border_dist_val=bd
                )
                rgb_list.append(rgb)
                tab_list.append(_zscore_features(feats, "stage1"))

            seg_probs, tile_probs = _run_stage1_gpu_chunk(rgb_list, tab_list)

            for (xl, yl), sp, tp in zip(chunk_coords, seg_probs, tile_probs):
                mx0 = int(round((xl * s1_sx) / MAP_DS))
                my0 = int(round((yl * s1_sy) / MAP_DS))
                mx1 = int(round(((xl + STAGE1_TILE_SIZE) * s1_sx) / MAP_DS))
                my1 = int(round(((yl + STAGE1_TILE_SIZE) * s1_sy) / MAP_DS))
                tw_m = max(1, mx1 - mx0)
                th_m = max(1, my1 - my0)
                sp_res = cv2.resize(sp, (tw_m, th_m), interpolation=cv2.INTER_AREA)

                cx0_m = max(0, mx0)
                cy0_m = max(0, my0)
                cx1_m = min(map_w, mx0 + tw_m)
                cy1_m = min(map_h, my0 + th_m)
                if cx1_m <= cx0_m or cy1_m <= cy0_m:
                    continue
                sx0_m, sy0_m = cx0_m - mx0, cy0_m - my0
                sx1_m, sy1_m = sx0_m + (cx1_m - cx0_m), sy0_m + (cy1_m - cy0_m)
                prob_map[cy0_m:cy1_m, cx0_m:cx1_m] = np.maximum(
                    prob_map[cy0_m:cy1_m, cx0_m:cx1_m],
                    sp_res[sy0_m:sy1_m, sx0_m:sx1_m],
                )
                tile_prob_map[cy0_m:cy1_m, cx0_m:cx1_m] = np.maximum(
                    tile_prob_map[cy0_m:cy1_m, cx0_m:cx1_m], float(tp)
                )

        candidates = _extract_candidates_from_heatmap(
            prob_map, tile_prob_map, tmask_thumb, level0_w, level0_h, mpp_x
        )

        if len(candidates) > 0:
            patch_jobs = []
            for c_idx, cand in enumerate(candidates):
                pts_use = (
                    cand["verify_pts_l0"][:3]
                    if c_idx < 16
                    else cand["verify_pts_l0"][:1]
                )
                for px0, py0 in pts_use:
                    x2 = int(
                        np.clip(
                            round(px0 / s2_sx - STAGE2_PATCH_SIZE * 0.5),
                            0,
                            max(0, s2_w - STAGE2_PATCH_SIZE),
                        )
                    )
                    y2 = int(
                        np.clip(
                            round(py0 / s2_sy - STAGE2_PATCH_SIZE * 0.5),
                            0,
                            max(0, s2_h - STAGE2_PATCH_SIZE),
                        )
                    )
                    patch_jobs.append((c_idx, x2, y2, px0, py0))

            patch_jobs.sort(key=lambda j: (j[2] // s2_th, j[1] // s2_tw))
            reader.prefetch_regions(
                s2_lvl,
                [
                    (x2, y2, STAGE2_PATCH_SIZE, STAGE2_PATCH_SIZE)
                    for _, x2, y2, _, _ in patch_jobs
                ],
            )

            s2_rgbs = []
            s2_tabs = []
            for _, x2, y2, px0, py0 in patch_jobs:
                rgb2 = reader.read_region_level(
                    s2_lvl, x2, y2, STAGE2_PATCH_SIZE, STAGE2_PATCH_SIZE
                )
                bd = _lookup_border_dist(bdist_thumb, px0, py0, level0_w, level0_h)
                feats2 = compute_patch_stain_features(
                    rgb2, stain_decomposer, border_dist_val=bd
                )
                s2_rgbs.append(rgb2)
                s2_tabs.append(_zscore_features(feats2, "stage2"))

            s2_probs = _run_stage2_gpu_batch(s2_rgbs, s2_tabs)

            per_cand_scores = [[] for _ in range(len(candidates))]
            for (c_idx, _, _, _, _), p2 in zip(patch_jobs, s2_probs):
                per_cand_scores[c_idx].append(float(p2))

            clean_candidates = []
            for c_idx, cand in enumerate(candidates):
                sc_list = per_cand_scores[c_idx]
                s2_max = float(max(sc_list)) if sc_list else 0.0
                s2_mean = float(np.mean(sc_list)) if sc_list else 0.0
                s2_agg = 0.65 * s2_max + 0.35 * s2_mean
                clean_candidates.append(
                    {
                        "x0": int(cand["x0"]),
                        "y0": int(cand["y0"]),
                        "s1_peak": round(float(cand["s1_peak"]), 5),
                        "s1_p90": round(float(cand["s1_p90"]), 5),
                        "s1_tile": round(float(cand["s1_tile"]), 5),
                        "s2_prob": round(s2_agg, 5),
                        "s2_max": round(s2_max, 5),
                        "comp_diam_um": round(float(cand["comp_diam_um"]), 1),
                        "comp_area_um2": round(float(cand["comp_area_um2"]), 1),
                    }
                )
        else:
            clean_candidates = []

    return sid, clean_candidates


def run_slide_set_inference(slide_ids, desc="slides"):
    """Run concurrent dual-scale whole-slide inference over a list of slide_ids."""
    t_start = time.time()
    results = {}
    failures = []

    def _safe_infer(sid):
        for attempt in range(3):
            try:
                return infer_single_slide(sid)
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1.0 * (attempt + 1))

    with ThreadPoolExecutor(max_workers=INFER_WORKERS) as ex:
        futs = {ex.submit(_safe_infer, sid): sid for sid in slide_ids}
        done = 0
        for fut in as_completed(futs):
            sid = futs[fut]
            try:
                s_id, cands = fut.result()
                results[s_id] = cands
            except Exception as e:
                failures.append((sid, str(e)))
            done += 1
            if done % 18 == 0 or done == len(slide_ids):
                print(
                    f"[Infer {desc}] Completed {done}/{len(slide_ids)} slides "
                    f"({time.time()-t_start:.1f}s)"
                )

    for sid, err in list(failures):
        s_id, cands = infer_single_slide(sid)
        results[s_id] = cands
        failures.remove((sid, err))

    assert len(results) == len(slide_ids), f"Missing inference results for {desc}"
    return results


def _logit(p, eps=1e-5):
    p = float(np.clip(p, eps, 1.0 - eps))
    return math.log(p / (1.0 - p))


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def score_candidates_to_detections(candidates, level0_w, level0_h, fusion_cfg):
    """Convert raw Stage-1 + Stage-2 candidates into sorted [[p, x, y], ...] detections."""
    mode = fusion_cfg["mode"]
    w1 = float(fusion_cfg["w1"])
    w2 = float(fusion_cfg["w2"])
    w_tile = float(fusion_cfg.get("w_tile", 0.0))
    min_emit = float(fusion_cfg.get("min_emit", 0.02))
    size_damp = bool(fusion_cfg.get("size_damp", True))

    dets = []
    for c in candidates:
        s1_seg = 0.70 * float(c["s1_peak"]) + 0.30 * float(c["s1_p90"])
        s1_comb = (
            (1.0 - w_tile) * s1_seg + w_tile * float(c["s1_tile"])
            if w_tile > 0.0
            else s1_seg
        )
        s2_p = float(c["s2_prob"])

        if mode == "geo":
            p = (max(s1_comb, 1e-6) ** w1) * (max(s2_p, 1e-6) ** w2)
        elif mode == "logit":
            p = _sigmoid(w1 * _logit(s1_comb) + w2 * _logit(s2_p))
        elif mode == "linear":
            p = w1 * s1_comb + w2 * s2_p
        else:
            raise ValueError(f"Unknown fusion mode: {mode}")

        if size_damp and float(c["comp_diam_um"]) < 60.0 and s2_p < 0.65:
            p *= 0.65

        p = float(np.clip(p, 0.0, 1.0))
        if not math.isfinite(p) or p < min_emit:
            continue

        x = int(np.clip(int(c["x0"]), 0, level0_w - 1))
        y = int(np.clip(int(c["y0"]), 0, level0_h - 1))
        dets.append([round(p, 5), x, y])

    dets.sort(key=lambda d: d[0], reverse=True)
    return dets[:MAX_CANDIDATES_PER_SLIDE]


def write_detection_csv(out_path, slide_ids, candidates_map, fusion_cfg):
    """Write submission-format CSV (slide_id,detections) with exact JSON quoting."""
    total_dets = 0
    non_empty_slides = 0
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["slide_id", "detections"])
        for sid in slide_ids:
            meta = slide_meta_map[sid]
            dets = score_candidates_to_detections(
                candidates_map[sid],
                int(meta["level0_w"]),
                int(meta["level0_h"]),
                fusion_cfg,
            )
            if len(dets) > 0:
                non_empty_slides += 1
                total_dets += len(dets)
            writer.writerow([sid, json.dumps(dets, separators=(",", ":"))])
    return non_empty_slides, total_dets


def run_official_validation_scorer(pred_csv_path, out_json_path):
    """Invoke the official CAMELYON16 level-5 FROC validation scorer."""
    subprocess.run(
        [
            sys.executable,
            SCORER_PATH,
            "--submission",
            str(pred_csv_path),
            "--output",
            str(out_json_path),
        ],
        check=True,
    )
    with open(out_json_path, "r") as f:
        payload = json.load(f)
    return float(payload["score"]), payload


# =============================================================================
# 8. Validation Inference (All 54 split=validation Slides) & Official FROC Ablation
# =============================================================================
val_slide_ids = val_df["slide_id"].tolist()
print(
    f"[Step 3] Running unified dual-scale inference on {len(val_slide_ids)} validation slides..."
)
val_candidates_map = run_slide_set_inference(val_slide_ids, desc="validation")

with open(WORKING_DIR / "val_raw_candidates.json", "w") as f:
    json.dump(val_candidates_map, f)

FUSION_CANDIDATES = [
    (
        "stage1_only",
        {
            "mode": "geo",
            "w1": 1.00,
            "w2": 0.00,
            "w_tile": 0.15,
            "min_emit": 0.02,
            "size_damp": True,
        },
    ),
    (
        "dual_geo_balanced",
        {
            "mode": "geo",
            "w1": 0.45,
            "w2": 0.55,
            "w_tile": 0.15,
            "min_emit": 0.02,
            "size_damp": True,
        },
    ),
    (
        "dual_logit_blend",
        {
            "mode": "logit",
            "w1": 0.40,
            "w2": 0.60,
            "w_tile": 0.15,
            "min_emit": 0.02,
            "size_damp": True,
        },
    ),
]

best_val_froc = -1.0
best_cfg_name = None
best_fusion_cfg = None
best_val_payload = None
best_ne_tot = (0, 0)

for cfg_name, cfg in FUSION_CANDIDATES:
    ne_s, tot_d = write_detection_csv(
        VAL_PRED_PATH, val_slide_ids, val_candidates_map, cfg
    )
    froc_score, payload = run_official_validation_scorer(VAL_PRED_PATH, VAL_SCORE_PATH)
    print(
        f"[Val FROC Ablation] {cfg_name:18s} | FROC={froc_score:.5f} | "
        f"non_empty={ne_s}/{len(val_slide_ids)} | total_dets={tot_d}"
    )
    if froc_score > best_val_froc:
        best_val_froc = froc_score
        best_cfg_name = cfg_name
        best_fusion_cfg = cfg
        best_val_payload = payload
        best_ne_tot = (ne_s, tot_d)

if best_cfg_name != FUSION_CANDIDATES[-1][0]:
    val_ne, val_tot = write_detection_csv(
        VAL_PRED_PATH, val_slide_ids, val_candidates_map, best_fusion_cfg
    )
    with open(VAL_SCORE_PATH, "w") as f:
        json.dump(best_val_payload, f, indent=2)
else:
    val_ne, val_tot = best_ne_tot

validation_froc = float(best_val_froc)
final_val_payload = best_val_payload

with open(WORKING_DIR / "selected_fusion_config.json", "w") as f:
    json.dump(
        {
            "name": best_cfg_name,
            "config": best_fusion_cfg,
            "validation_froc": validation_froc,
            "scorer_payload": final_val_payload,
        },
        f,
        indent=2,
    )

print(
    f"[Step 3] Selected fusion='{best_cfg_name}' | Official Validation FROC={validation_froc:.5f} | "
    f"non_empty={val_ne}/{len(val_slide_ids)} | total_dets={val_tot}"
)

# =============================================================================
# 9. Test Inference (All 129 test.csv Slides — 100% Identical Pipeline) & Audit
# =============================================================================
test_slide_ids = test_df["slide_id"].tolist()
assert (
    test_slide_ids == sample_sub_df["slide_id"].tolist()
), "Test slide_id order mismatch!"

print(
    f"[Step 3] Running identical dual-scale inference on {len(test_slide_ids)} test slides..."
)
test_candidates_map = run_slide_set_inference(test_slide_ids, desc="test")

with open(WORKING_DIR / "test_raw_candidates.json", "w") as f:
    json.dump(test_candidates_map, f)

test_ne, test_tot = write_detection_csv(
    SUBMISSION_PATH, test_slide_ids, test_candidates_map, best_fusion_cfg
)

sub_check_df = pd.read_csv(SUBMISSION_PATH)
assert list(sub_check_df.columns) == [
    "slide_id",
    "detections",
], f"Invalid submission columns: {list(sub_check_df.columns)}"
assert len(sub_check_df) == len(
    sample_sub_df
), f"Row count mismatch: {len(sub_check_df)} vs {len(sample_sub_df)}"
assert (
    sub_check_df["slide_id"].tolist() == sample_sub_df["slide_id"].tolist()
), "Submission slide_id order does not match sample_submission.csv!"
assert not sub_check_df["detections"].isna().any(), "NaN values found in detections!"

checked_dets = 0
for row in sub_check_df.itertuples(index=False):
    parsed = json.loads(row.detections)
    assert isinstance(parsed, list), f"Non-list detections for {row.slide_id}"
    w0 = int(slide_meta_map[row.slide_id]["level0_w"])
    h0 = int(slide_meta_map[row.slide_id]["level0_h"])
    for det in parsed:
        assert len(det) == 3, f"Invalid detection triple for {row.slide_id}: {det}"
        p, x, y = det
        assert isinstance(p, (int, float)) and math.isfinite(p) and 0.0 <= p <= 1.0
        assert isinstance(x, int) and 0 <= x < w0
        assert isinstance(y, int) and 0 <= y < h0
        checked_dets += 1

print(
    f"[Step 3] Submission verified at {SUBMISSION_PATH} | slides={len(sub_check_df)} | "
    f"non_empty={test_ne}/{len(test_slide_ids)} | total_dets={checked_dets} | "
    f"Step 3 elapsed={time.time()-t0_step3:.1f}s | Total elapsed={time.time()-t0_global:.1f}s"
)
print(f"Final Validation Score: {validation_froc}")
