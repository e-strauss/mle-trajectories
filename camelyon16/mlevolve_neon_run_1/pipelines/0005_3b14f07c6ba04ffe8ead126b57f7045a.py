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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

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
STAGE2_CTX_DIR = WORKING_DIR / "stage2_ctx_patches"
HNM_S1_IMG_DIR = WORKING_DIR / "hnm_s1_images"
HNM_S1_MSK_DIR = WORKING_DIR / "hnm_s1_masks"
HNM_S2_IMG_DIR = WORKING_DIR / "hnm_s2_images"
HNM_S2_CTX_DIR = WORKING_DIR / "hnm_s2_ctx"

for d in [
    WORKING_DIR,
    SUBMISSION_DIR,
    TISSUE_MASK_DIR,
    STAGE1_IMG_DIR,
    STAGE1_MSK_DIR,
    STAGE2_IMG_DIR,
    STAGE2_CTX_DIR,
    HNM_S1_IMG_DIR,
    HNM_S1_MSK_DIR,
    HNM_S2_IMG_DIR,
    HNM_S2_CTX_DIR,
]:
    d.mkdir(parents=True, exist_ok=True)

# Multi-magnification (5x+20x) sampling, modeling & inference constants
TARGET_THUMB_DS = 64.0  # ~64x downsample for recall-safe whole-slide tissue masking
TARGET_STAGE1_DS = 8.0  # ~8x downsample (Level 3, ~5x mag) for fast dense segmentation
TARGET_CTX_DS = 8.0  # ~8x downsample (Level 3, ~5x mag) for Stage-2 architectural context
TARGET_STAGE2_DS = 2.0  # ~2x downsample (Level 1, ~20x mag) for cellular verification
STAGE1_TILE_SIZE = 512  # 512x512 RGB tiles at ~Level 2 (~0.5mm x 0.5mm)
STAGE1_MASK_SIZE = 256  # 256x256 segmentation mask
STAGE2_PATCH_SIZE = 256  # 256x256 RGB patches at ~Level 1 (~125um x 125um)
MIN_TISSUE_FRAC = 0.02  # Recall-safe tissue threshold for candidate tiles (train/val/test)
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

STAGE1_R1_EPOCHS = 6
STAGE1_R2_EPOCHS = 5
STAGE1B_EPOCHS = 6
STAGE1_EPOCHS = STAGE1_R1_EPOCHS
STAGE2_EPOCHS = 6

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

    k_close = max(5, int(round(min(h, w) * 0.005)) | 1)
    k_dil = max(3, int(round(min(h, w) * 0.002)) | 1)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
    kernel_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil))

    mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel_close)
    mask = ndimage.binary_fill_holes(mask > 0).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    min_cc_area = max(12, int(0.00003 * h * w))
    clean_mask = np.zeros_like(mask)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_cc_area:
            clean_mask[labels == lbl] = 1

    if clean_mask.sum() > 0:
        clean_mask = cv2.dilate(clean_mask, kernel_dil, iterations=1)

    if clean_mask.sum() < 25:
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
    step = (
        8
        if min(h, w) >= 512
        else (4 if min(h, w) >= 256 else (2 if min(h, w) >= 128 else 1))
    )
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
    compute_features=True,
):
    """
    Generate dense Stage-1 (~Level 3) tissue tile coordinates and engineered
    thumbnail-level features for a slide. Identical tile filtering across train/val/test.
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
        ty0 = int(math.floor(y * sy_to_thumb))
        ty1 = min(th, max(ty0 + 1, int(math.ceil((y + tile_size) * sy_to_thumb))))
        for x in range(0, lvl_w, stride):
            tx0 = int(math.floor(x * sx_to_thumb))
            tx1 = min(tw, max(tx0 + 1, int(math.ceil((x + tile_size) * sx_to_thumb))))
            sub_mask = tissue_mask[ty0:ty1, tx0:tx1]
            if sub_mask.size == 0:
                continue
            t_frac = float(sub_mask.mean())
            if t_frac < min_tissue_frac:
                continue
            if compute_features:
                sub_hem = he_maps[ty0:ty1, tx0:tx1, 0]
                sub_eos = he_maps[ty0:ty1, tx0:tx1, 1]
                sub_bd = border_dist_norm[ty0:ty1, tx0:tx1]
                t_idx = sub_mask > 0
                hem_vals = sub_hem[t_idx]
                hem_mean = float(hem_vals.mean())
                hem_p90 = float(np.percentile(hem_vals, 90))
                eos_mean = float(sub_eos[t_idx].mean())
                bd_mean = float(sub_bd[t_idx].mean())
            else:
                hem_mean = 0.0
                hem_p90 = 0.0
                eos_mean = 0.0
                bd_mean = 0.0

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
        except TypeError:
            if "drop_path_rate" in kwargs:
                try:
                    kw2 = {k: v for k, v in kwargs.items() if k != "drop_path_rate"}
                    model = timm.create_model(name, pretrained=pretrained, **kw2)
                    return model, name
                except Exception as e2:
                    last_err = e2
            else:
                last_err = TypeError(f"Unsupported kwargs for {name}")
        except Exception as e:
            last_err = e
    raise RuntimeError(
        f"Failed to create any timm backbone from {preferred_names}: {last_err}"
    )


def _resolve_stride_4_8_16_32_indices(feature_info):
    """Select 4 feature indices corresponding to strides [4, 8, 16, 32]."""
    reductions = list(feature_info.reduction())
    target_strides = [4, 8, 16, 32]
    selected = []
    for st in target_strides:
        matches = [i for i, r in enumerate(reductions) if int(r) == st]
        if matches:
            selected.append(matches[-1])
    if len(selected) == 4 and len(set(selected)) == 4:
        return tuple(selected)
    n = len(reductions)
    assert n >= 4, f"Expected at least 4 encoder stages, got reductions={reductions}"
    return tuple(range(n - 4, n))


class Stage1DualHeadUNetFPN(nn.Module):
    """
    Stage-1 whole-slide dense lesion segmentation + focal presence detector.
    - Encoder: Configurable ImageNet-22k/21k/1k backbone with drop_path_rate
      and automatic 4-stage stride-[4, 8, 16, 32] feature extraction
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
        drop_path_rate=0.20,
        out_indices=None,
    ):
        super().__init__()
        candidates = (
            tuple(backbone_names)
            if backbone_names is not None
            else self.DEFAULT_BACKBONES
        )
        create_kw = {
            "pretrained": pretrained,
            "features_only": True,
            "drop_path_rate": float(drop_path_rate),
        }
        if out_indices is not None:
            create_kw["out_indices"] = tuple(out_indices)
        self.encoder, self.backbone_name = _create_timm_backbone(
            candidates, **create_kw
        )
        all_channels = list(self.encoder.feature_info.channels())
        if out_indices is not None and len(all_channels) == 4:
            self.stage_indices = (0, 1, 2, 3)
        else:
            self.stage_indices = _resolve_stride_4_8_16_32_indices(
                self.encoder.feature_info
            )
        enc_channels = [all_channels[i] for i in self.stage_indices]
        assert len(enc_channels) == 4, f"Expected 4 encoder stages, got {enc_channels}"
        self.enc_channels = enc_channels
        self.drop_path_rate = float(drop_path_rate)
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
        raw_feats = self.encoder(x)
        f1 = self._to_nchw(raw_feats[self.stage_indices[0]], self.enc_channels[0])
        f2 = self._to_nchw(raw_feats[self.stage_indices[1]], self.enc_channels[1])
        f3 = self._to_nchw(raw_feats[self.stage_indices[2]], self.enc_channels[2])
        f4 = self._to_nchw(raw_feats[self.stage_indices[3]], self.enc_channels[3])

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


class Stage2DualScaleVerifier(nn.Module):
    """
    Stage-2 Dual-Scale Multi-Magnification Verifier:
    - 20x Local Cellular Encoder (EfficientNetV2-S or ConvNeXt-Tiny)
    - 5x Concentric Architectural Context Encoder (ResNet34d)
    - Cross-Scale Attention Gating between projected 20x and 5x embeddings
    - Multimodal Fusion with z-scored H&E/border-distance MLP
    """

    DEFAULT_BACKBONES = (
        "tf_efficientnetv2_s.in21k_ft_in1k",
        "tf_efficientnetv2_s.in1k",
        "seresnext50_32x4d",
        "resnet50d",
    )
    DEFAULT_CTX_BACKBONES = (
        "resnet34d",
        "resnet34",
        "resnet18d",
    )

    def __init__(
        self,
        backbone_names=None,
        ctx_backbone_names=None,
        pretrained=True,
        num_tab_features=6,
        embed_dim=256,
        drop_rate=0.30,
        drop_path_rate=0.20,
        ctx_drop_path_rate=0.10,
    ):
        super().__init__()
        candidates = (
            tuple(backbone_names)
            if backbone_names is not None
            else self.DEFAULT_BACKBONES
        )
        ctx_candidates = (
            tuple(ctx_backbone_names)
            if ctx_backbone_names is not None
            else self.DEFAULT_CTX_BACKBONES
        )
        self.encoder, self.backbone_name = _create_timm_backbone(
            candidates,
            pretrained=pretrained,
            num_classes=0,
            global_pool="",
            drop_path_rate=drop_path_rate,
        )
        self.ctx_encoder, self.ctx_backbone_name = _create_timm_backbone(
            ctx_candidates,
            pretrained=pretrained,
            num_classes=0,
            global_pool="",
            drop_path_rate=ctx_drop_path_rate,
        )
        self.num_tab_features = int(num_tab_features)
        self.embed_dim = int(embed_dim)

        with torch.no_grad():
            dummy = torch.zeros(1, 3, 256, 256)
            feat = self.encoder(dummy)
            vis_dim = int(feat.shape[1]) if feat.ndim == 4 else int(feat.shape[-1])
            cfeat = self.ctx_encoder(dummy)
            ctx_dim = int(cfeat.shape[1]) if cfeat.ndim == 4 else int(cfeat.shape[-1])
        self.vis_dim = vis_dim
        self.ctx_dim = ctx_dim

        self.gem_pool = GeM2d(p=3.0, learnable=True)
        self.vis_proj = nn.Sequential(
            nn.LayerNorm(vis_dim * 2),
            nn.Dropout(drop_rate),
            nn.Linear(vis_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(inplace=True),
        )

        self.ctx_gem_pool = GeM2d(p=2.5, learnable=True)
        self.ctx_proj = nn.Sequential(
            nn.LayerNorm(ctx_dim * 2),
            nn.Dropout(drop_rate),
            nn.Linear(ctx_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(inplace=True),
        )

        self.cross_gate = nn.Sequential(
            nn.Linear(embed_dim * 4, embed_dim * 2),
            nn.LayerNorm(embed_dim * 2),
            nn.SiLU(inplace=True),
            nn.Dropout(drop_rate * 0.5),
            nn.Linear(embed_dim * 2, embed_dim * 2),
            nn.Sigmoid(),
        )
        self.cross_fuse = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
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

    def forward(self, x, x_ctx=None, tab_feats=None):
        B = x.shape[0]
        feat_map = self.encoder(x)
        if feat_map.ndim == 4:
            g_pool = self.gem_pool(feat_map)
            m_pool = F.adaptive_max_pool2d(feat_map, (1, 1)).flatten(1)
            pooled = torch.cat([g_pool, m_pool], dim=1)
        else:
            pooled = torch.cat([feat_map, feat_map], dim=1)
        vis_emb = self.vis_proj(pooled)

        if x_ctx is not None:
            ctx_map = self.ctx_encoder(x_ctx)
            if ctx_map.ndim == 4:
                cg_pool = self.ctx_gem_pool(ctx_map)
                ca_pool = F.adaptive_avg_pool2d(ctx_map, (1, 1)).flatten(1)
                ctx_pooled = torch.cat([cg_pool, ca_pool], dim=1)
            else:
                ctx_pooled = torch.cat([ctx_map, ctx_map], dim=1)
            ctx_emb = self.ctx_proj(ctx_pooled)
        else:
            ctx_emb = vis_emb.new_zeros((B, self.embed_dim))

        gate_in = torch.cat(
            [vis_emb, ctx_emb, vis_emb * ctx_emb, torch.abs(vis_emb - ctx_emb)],
            dim=1,
        )
        g_vis, g_ctx = self.cross_gate(gate_in).chunk(2, dim=1)
        fused_vis = self.cross_fuse(
            torch.cat([vis_emb * (0.5 + g_vis), ctx_emb * (0.5 + g_ctx)], dim=1)
        )

        if tab_feats is None:
            tab_feats = x.new_zeros((B, self.num_tab_features))
        tab_emb = self.tab_encoder(tab_feats)

        fused = torch.cat([fused_vis, tab_emb], dim=1)
        logit = self.classifier(fused)
        return {
            "logit": logit,
            "embedding": fused_vis,
        }


Stage2CellularVerifier = Stage2DualScaleVerifier


class IgnoreAwareFROCDetectionLoss(nn.Module):
    """
    Composite Stage-1 loss with per-tile normalized Soft Tversky for micro/macro balance:
      1. Ignore-masked Pixel Focal Loss (higher positive alpha=0.70, skips mask==255)
      2. Per-tile normalized Ignore-masked Soft Tversky Loss over positive tiles
         + dedicated bounded negative-tile false-positive suppression penalty
      3. Sample-weighted Auxiliary Tile Presence BCE Loss (with mild label smoothing)
    """

    def __init__(
        self,
        focal_alpha=0.70,
        focal_gamma=2.0,
        tversky_alpha=0.45,
        tversky_beta=0.55,
        focal_weight=1.0,
        tversky_weight=1.0,
        tile_bce_weight=0.40,
        neg_fp_weight=0.50,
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
        self.neg_fp_weight = float(neg_fp_weight)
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
        valid_f = valid.float()
        targets = (masks == 1).float()

        if sample_weights is None:
            sw = seg_logits.new_ones((B,))
        else:
            sw = sample_weights.to(seg_logits.device, dtype=seg_logits.dtype).view(B)
        sw_norm = sw / (sw.mean().clamp(min=1e-6))
        sw_spatial = sw_norm.view(B, 1, 1) * valid_f

        bce = F.binary_cross_entropy_with_logits(seg_logits, targets, reduction="none")
        probs = torch.sigmoid(seg_logits)
        pt = torch.where(targets > 0.5, probs, 1.0 - probs)
        alpha_t = torch.where(targets > 0.5, self.focal_alpha, 1.0 - self.focal_alpha)
        focal_map = alpha_t * ((1.0 - pt).clamp(min=1e-6) ** self.focal_gamma) * bce
        valid_denom = sw_spatial.sum().clamp(min=1.0)
        focal_loss = (focal_map * sw_spatial).sum() / valid_denom

        # Per-sample normalized Soft Tversky over positive tiles + negative FP suppression
        p_valid = probs.float() * valid_f
        t_valid = targets.float() * valid_f
        inv_t = 1.0 - targets.float()

        tp_i = (p_valid * t_valid).sum(dim=(1, 2))
        fp_i = (p_valid * inv_t).sum(dim=(1, 2))
        fn_i = ((1.0 - probs.float()) * t_valid).sum(dim=(1, 2))
        t_sum_i = t_valid.sum(dim=(1, 2))
        v_sum_i = valid_f.sum(dim=(1, 2))

        sw_f = sw_norm.float()
        pos_mask = t_sum_i > 0.5
        neg_mask = (t_sum_i <= 0.5) & (v_sum_i > 0.5)

        if pos_mask.any():
            tversky_i = (tp_i + self.smooth) / (
                tp_i + self.tversky_alpha * fp_i + self.tversky_beta * fn_i + self.smooth
            )
            pos_w = sw_f * pos_mask.float()
            pos_tversky_loss = ((1.0 - tversky_i) * pos_w).sum() / pos_w.sum().clamp(
                min=1e-6
            )
        else:
            pos_tversky_loss = seg_logits.new_zeros((), dtype=torch.float32)

        if neg_mask.any():
            v_denom_i = v_sum_i.clamp(min=1.0)
            neg_fp_lin_i = fp_i / v_denom_i
            neg_fp_sq_sum_i = ((p_valid * p_valid) * inv_t).sum(dim=(1, 2))
            neg_fp_sq_i = neg_fp_sq_sum_i / v_denom_i
            neg_fp_focal_i = neg_fp_sq_sum_i / (neg_fp_sq_sum_i + 32.0)
            neg_fp_i = (
                0.35 * neg_fp_lin_i + 0.35 * neg_fp_sq_i + 0.30 * neg_fp_focal_i
            )
            neg_w = sw_f * neg_mask.float()
            neg_fp_loss = (neg_fp_i * neg_w).sum() / neg_w.sum().clamp(min=1e-6)
        else:
            neg_fp_loss = seg_logits.new_zeros((), dtype=torch.float32)

        tversky_loss = (pos_tversky_loss + self.neg_fp_weight * neg_fp_loss).to(
            seg_logits.dtype
        )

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
            "tversky": float(pos_tversky_loss.detach().item()),
            "neg_fp": float(neg_fp_loss.detach().item()),
            "tile_bce": float(tile_loss.detach().item()),
        }


class SampleWeightedFocalBCELoss(nn.Module):
    """Stage-2 dual-scale verifier sample-weighted Binary Focal Loss with label smoothing."""

    def __init__(self, alpha=0.50, gamma=2.0, label_smoothing=0.02):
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
        is_backbone = name.startswith("encoder.") or name.startswith("ctx_encoder.")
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
        ctx_lvl = reader.get_best_level_for_downsample(TARGET_CTX_DS)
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
            "ctx_lvl": int(ctx_lvl),
            "ctx_ds": float(reader.levels[ctx_lvl]["downsample"]),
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

# Fit Macenko H&E Stain Reference STRICTLY on split=train tissue pixels (parallelized)
t_s = time.time()


def _sample_stain_pixels_for_slide(sid_seed):
    sid, s_idx = sid_seed
    thumb = thumbs_cache[sid]
    sub = thumb[::2, ::2] if min(thumb.shape[:2]) >= 512 else thumb
    tmask, _, _ = compute_tissue_mask(sub, stain_decomposer=None)
    ys, xs = np.where(tmask > 0)
    if len(ys) == 0:
        return sid, None
    rng_loc = np.random.RandomState(SEED + s_idx * 17)
    n_pick = min(2500, len(ys))
    idx = rng_loc.choice(len(ys), size=n_pick, replace=False)
    return sid, sub[ys[idx], xs[idx]]


train_sid_pairs = [(sid, i) for i, sid in enumerate(train_df["slide_id"].tolist())]
stain_samples_by_sid = {}
with ThreadPoolExecutor(max_workers=16) as ex:
    for sid, pix in ex.map(_sample_stain_pixels_for_slide, train_sid_pairs):
        if pix is not None:
            stain_samples_by_sid[sid] = pix

train_tissue_rgb_samples = [
    stain_samples_by_sid[sid]
    for sid in train_df["slide_id"].tolist()
    if sid in stain_samples_by_sid
]
all_train_rgb = np.concatenate(train_tissue_rgb_samples, axis=0)
stain_decomposer = HEDStainDecomposer().fit_from_rgb_pixels(all_train_rgb)
stain_ref_dict = stain_decomposer.to_dict()
stain_ref_dict["median_train_mpp"] = median_train_mpp
with open(WORKING_DIR / "train_stain_reference.json", "w") as f:
    json.dump(stain_ref_dict, f, indent=2)

del train_tissue_rgb_samples, all_train_rgb, stain_samples_by_sid
print(
    f"[Step 1] Fitted Macenko H&E stain reference on split=train in {time.time()-t_s:.1f}s "
    f"| RGB mean={np.round(stain_decomposer.rgb_mean, 3).tolist()} | maxC={np.round(stain_decomposer.max_conc, 3).tolist()}"
)

# Compute Unsupervised Tissue Masks & Dense Level-3 Tissue Grids (All 399 Slides, parallelized)
t_s = time.time()
tissue_grid_rows = []
slide_border_dist_cache = {}
slide_tissue_mask_cache = {}


def _build_mask_and_grid_for_slide(rec):
    sid = rec["slide_id"]
    split_name = rec["split"]
    meta = slide_meta_map[sid]
    thumb = thumbs_cache[sid]
    tmask, he_maps, border_dist = compute_tissue_mask(
        thumb, stain_decomposer=stain_decomposer
    )

    cv2.imwrite(str(TISSUE_MASK_DIR / f"{sid}.png"), (tmask * 255).astype(np.uint8))

    t_idx = tmask > 0
    meta_upd = {
        "tissue_frac_slide": round(float(tmask.mean()), 5),
        "slide_hem_mean": round(float(he_maps[..., 0][t_idx].mean()), 4)
        if t_idx.any()
        else 0.0,
        "slide_eos_mean": round(float(he_maps[..., 1][t_idx].mean()), 4)
        if t_idx.any()
        else 0.0,
    }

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
        compute_features=(split_name == "train"),
    )
    for r in grid_rows:
        r["split"] = split_name
    meta_upd["n_stage1_tissue_tiles"] = len(grid_rows)

    if split_name == "train":
        return sid, meta_upd, grid_rows, tmask, border_dist
    return sid, meta_upd, grid_rows, None, None


with ThreadPoolExecutor(max_workers=16) as ex:
    for sid, meta_upd, grid_rows, tmask_tr, bdist_tr in ex.map(
        _build_mask_and_grid_for_slide, all_slide_records
    ):
        slide_meta_map[sid].update(meta_upd)
        tissue_grid_rows.extend(grid_rows)
        if tmask_tr is not None:
            slide_tissue_mask_cache[sid] = tmask_tr
            slide_border_dist_cache[sid] = bdist_tr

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


def is_outside_tumor_with_margin(
    x0, y0, tumor_polys, margin_um=160.0, mpp=0.243, box_wh=None
):
    """
    Return True iff Level-0 point (x0, y0) or box (x0, y0, w0, h0) lies strictly
    outside all tumor polygons by at least margin_um microns using exact
    cv2.pointPolygonTest signed distance for leak-free hard-negative mining.
    """
    if not tumor_polys:
        return True
    margin_px = float(margin_um) / max(float(mpp), 1e-4)
    if box_wh is None:
        px, py = float(x0), float(y0)
        for poly in tumor_polys:
            if (
                px < float(poly[:, 0].min()) - margin_px
                or px > float(poly[:, 0].max()) + margin_px
                or py < float(poly[:, 1].min()) - margin_px
                or py > float(poly[:, 1].max()) + margin_px
            ):
                continue
            dist = cv2.pointPolygonTest(poly.astype(np.float32), (px, py), True)
            if dist >= -margin_px:
                return False
        return True
    else:
        bx0, by0 = float(x0), float(y0)
        bw0, bh0 = float(box_wh[0]), float(box_wh[1])
        bx1, by1 = bx0 + bw0, by0 + bh0
        ex0, ey0 = bx0 - margin_px, by0 - margin_px
        ex1, ey1 = bx1 + margin_px, by1 + margin_px
        xs = np.linspace(bx0, bx1, 5)
        ys = np.linspace(by0, by1, 5)
        for poly in tumor_polys:
            pmin_x, pmax_x = float(poly[:, 0].min()), float(poly[:, 0].max())
            pmin_y, pmax_y = float(poly[:, 1].min()), float(poly[:, 1].max())
            if ex1 < pmin_x or ex0 > pmax_x or ey1 < pmin_y or ey0 > pmax_y:
                continue
            if np.any(
                (poly[:, 0] >= ex0)
                & (poly[:, 0] <= ex1)
                & (poly[:, 1] >= ey0)
                & (poly[:, 1] <= ey1)
            ):
                return False
            p_cv = poly.astype(np.float32)
            for gx in xs:
                for gy in ys:
                    if (
                        cv2.pointPolygonTest(p_cv, (float(gx), float(gy)), True)
                        >= -margin_px
                    ):
                        return False
        return True


def _lookup_border_dist(border_dist_map, x0, y0, level0_w, level0_h):
    th, tw = border_dist_map.shape[:2]
    tx = int(np.clip(round((x0 / max(1.0, float(level0_w))) * (tw - 1)), 0, tw - 1))
    ty = int(np.clip(round((y0 / max(1.0, float(level0_h))) * (th - 1)), 0, th - 1))
    return float(border_dist_map[ty, tx])


def _select_stratified_negative_tiles(tile_df, n_target, rng):
    """45% high-hematoxylin germinal centers + 30% subcapsular border (<0.25) + 25% diverse tissue."""
    n_total = len(tile_df)
    if n_total <= n_target:
        return tile_df
    n_hard = int(round(0.45 * n_target))
    n_border = int(round(0.30 * n_target))
    all_idx = np.arange(n_total)

    order = tile_df["hem_p90"].values.argsort()[::-1]
    top_pool = order[: max(n_hard * 2, min(n_total, 96))]
    chosen_hard = rng.choice(top_pool, size=min(n_hard, len(top_pool)), replace=False)

    rem_after_hard = np.setdiff1d(all_idx, chosen_hard)
    border_vals = tile_df["border_dist_norm"].values
    border_pool = rem_after_hard[border_vals[rem_after_hard] < 0.25]
    if len(border_pool) > 0:
        chosen_border = rng.choice(
            border_pool, size=min(n_border, len(border_pool)), replace=False
        )
    else:
        chosen_border = np.array([], dtype=int)

    chosen_so_far = np.concatenate([chosen_hard, chosen_border])
    rem = np.setdiff1d(all_idx, chosen_so_far)
    n_div = n_target - len(chosen_so_far)
    if n_div > 0 and len(rem) > 0:
        chosen_div = rng.choice(rem, size=min(n_div, len(rem)), replace=False)
        chosen = np.concatenate([chosen_so_far, chosen_div])
    else:
        chosen = chosen_so_far
    return tile_df.iloc[chosen].reset_index(drop=True)


def extract_dual_scale_for_train_slide(row_dict):
    """Extract Stage-1 (512x512 @ ~10x) and Stage-2 (256x256 @ ~20x + ~5x context) samples."""
    sid = row_dict["slide_id"]
    label = int(row_dict["label"])
    ann_status = str(row_dict["annotation_status"])
    center_id = int(row_dict["center_id"])

    meta = slide_meta_map[sid]
    lvls = slide_levels_map[sid]
    s1_info = lvls[meta["stage1_lvl"]]
    ctx_info = lvls[meta["ctx_lvl"]]
    s2_info = lvls[meta["stage2_lvl"]]

    s1_lvl = s1_info["level_idx"]
    s1_w, s1_h = int(s1_info["width"]), int(s1_info["height"])
    s1_sx, s1_sy = float(s1_info["downsample_x"]), float(s1_info["downsample_y"])

    ctx_lvl = ctx_info["level_idx"]
    ctx_sx, ctx_sy = float(ctx_info["downsample_x"]), float(ctx_info["downsample_y"])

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

    # Plan Stage-1 tile coordinates (Level 2 ~10x, 512x512)
    s1_candidates = []
    if label == 1 and len(t_polys) > 0:
        micro_rows = lesions_df[lesions_df["lesion_category"] == "micro"]
        macro_rows = lesions_df[lesions_df["lesion_category"] == "macro"]
        itc_rows = lesions_df[lesions_df["lesion_category"] == "itc"]

        for lr in micro_rows.itertuples(index=False):
            if len(s1_candidates) >= 64:
                break
            n_rep = 2 if len(micro_rows) <= 20 else 1
            for _ in range(n_rep):
                if len(s1_candidates) >= 64:
                    break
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

        n_macro_budget = max(14, 72 - len(s1_candidates))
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
            if len(lesions_df) > 0:
                tx0 = slide_tiles["x0"].values[:, None]
                ty0 = slide_tiles["y0"].values[:, None]
                tx1 = tx0 + slide_tiles["w0"].values[:, None]
                ty1 = ty0 + slide_tiles["h0"].values[:, None]
                lxmin = lesions_df["xmin"].values[None, :]
                lxmax = lesions_df["xmax"].values[None, :]
                lymin = lesions_df["ymin"].values[None, :]
                lymax = lesions_df["ymax"].values[None, :]
                ov = ~(
                    (tx1 < lxmin) | (tx0 > lxmax) | (ty1 < lymin) | (ty0 > lymax)
                )
                neg_df = slide_tiles.loc[~ov.any(axis=1)].reset_index(drop=True)
            else:
                neg_df = slide_tiles
            if len(neg_df) > 0:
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
                slide_tiles, n_target=34, rng=rng1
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

            if feats["tissue_frac"] < MIN_TISSUE_FRAC and tumor_frac == 0.0:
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

        s2_ctx_regions = []
        for x2, y2, _, _, _ in s2_candidates:
            cx0_tmp = (x2 + STAGE2_PATCH_SIZE * 0.5) * s2_sx
            cy0_tmp = (y2 + STAGE2_PATCH_SIZE * 0.5) * s2_sy
            x_ctx = int(round(cx0_tmp / ctx_sx - STAGE2_PATCH_SIZE * 0.5))
            y_ctx = int(round(cy0_tmp / ctx_sy - STAGE2_PATCH_SIZE * 0.5))
            s2_ctx_regions.append((x_ctx, y_ctx, STAGE2_PATCH_SIZE, STAGE2_PATCH_SIZE))
        reader.prefetch_regions(ctx_lvl, s2_ctx_regions)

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

            x_ctx = int(round(cx0 / ctx_sx - STAGE2_PATCH_SIZE * 0.5))
            y_ctx = int(round(cy0 / ctx_sy - STAGE2_PATCH_SIZE * 0.5))
            ctx_rgb = reader.read_region_level(
                ctx_lvl, x_ctx, y_ctx, STAGE2_PATCH_SIZE, STAGE2_PATCH_SIZE
            )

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
            ctx_rel = f"stage2_ctx_patches/{pname}_ctx.jpg"
            cv2.imwrite(
                str(WORKING_DIR / img_rel),
                cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), 95],
            )
            cv2.imwrite(
                str(WORKING_DIR / ctx_rel),
                cv2.cvtColor(ctx_rgb, cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), 93],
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
                    "ctx_path": ctx_rel,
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
# 5. STEP 2: Instantiate 4 Diverse Dual-Scale Models, Rebalanced Losses & Verify
# =============================================================================
S1A_BACKBONES = (
    "convnext_tiny.fb_in22k_ft_in1k",
    "convnext_tiny.fb_in1k",
    "convnext_tiny",
    "resnet34d",
)
S1B_BACKBONES = (
    "tf_efficientnetv2_s.in21k_ft_in1k",
    "tf_efficientnetv2_s.in1k",
    "seresnext50_32x4d",
    "resnet50d",
)
S2A_BACKBONES = (
    "tf_efficientnetv2_s.in21k_ft_in1k",
    "tf_efficientnetv2_s.in1k",
    "seresnext50_32x4d",
    "resnet50d",
)
S2B_BACKBONES = (
    "convnext_tiny.fb_in22k_ft_in1k",
    "convnext_tiny.fb_in1k",
    "convnext_tiny",
    "resnet50d",
)
S2_CTX_BACKBONES = (
    "resnet34d",
    "resnet34",
    "resnet18d",
)

stage1a_model = Stage1DualHeadUNetFPN(
    backbone_names=S1A_BACKBONES,
    pretrained=True,
    fpn_dim=128,
    num_tab_features=NUM_TAB_FEATURES,
    decoder_dropout=0.15,
    head_dropout=0.25,
    drop_path_rate=0.20,
).to(DEVICE)

stage1b_model = Stage1DualHeadUNetFPN(
    backbone_names=S1B_BACKBONES,
    pretrained=True,
    fpn_dim=128,
    num_tab_features=NUM_TAB_FEATURES,
    decoder_dropout=0.15,
    head_dropout=0.25,
    drop_path_rate=0.20,
).to(DEVICE)

stage1_model = stage1a_model  # primary Stage-1 handle

stage1_criterion = IgnoreAwareFROCDetectionLoss(
    focal_alpha=0.70,
    focal_gamma=2.0,
    tversky_alpha=0.45,
    tversky_beta=0.55,
    focal_weight=1.0,
    tversky_weight=1.0,
    tile_bce_weight=0.40,
    neg_fp_weight=0.50,
    ignore_index=255,
)

stage2a_model = Stage2DualScaleVerifier(
    backbone_names=S2A_BACKBONES,
    ctx_backbone_names=S2_CTX_BACKBONES,
    pretrained=True,
    num_tab_features=NUM_TAB_FEATURES,
    embed_dim=256,
    drop_rate=0.30,
    drop_path_rate=0.20,
    ctx_drop_path_rate=0.10,
).to(DEVICE)

stage2b_model = Stage2DualScaleVerifier(
    backbone_names=S2B_BACKBONES,
    ctx_backbone_names=S2_CTX_BACKBONES,
    pretrained=True,
    num_tab_features=NUM_TAB_FEATURES,
    embed_dim=256,
    drop_rate=0.30,
    drop_path_rate=0.20,
    ctx_drop_path_rate=0.10,
).to(DEVICE)

stage2_model = stage2a_model  # primary Stage-2 handle

stage2_criterion = SampleWeightedFocalBCELoss(
    alpha=0.50,
    gamma=2.0,
    label_smoothing=0.02,
)

# Dry-Run Architectural Integrity & Finite-Gradient Verification for ALL 4 Models
_x1 = torch.randn(2, 3, STAGE1_TILE_SIZE, STAGE1_TILE_SIZE, device=DEVICE)
_t1 = torch.randn(2, NUM_TAB_FEATURES, device=DEVICE)
_m1 = torch.zeros(
    2, STAGE1_MASK_SIZE, STAGE1_MASK_SIZE, dtype=torch.long, device=DEVICE
)
_m1[0, 60:76, 60:76] = 1
_m1[0, 128:, :] = 255
_y1 = torch.tensor([1.0, 0.0], device=DEVICE)
_w1 = torch.tensor([3.0, 1.0], device=DEVICE)

_dry_s1 = {}
for _tag, _mdl in [("stage1a", stage1a_model), ("stage1b", stage1b_model)]:
    _mdl.train()
    _mdl.zero_grad(set_to_none=True)
    _out = _mdl(_x1, _t1)
    assert _out["seg_logits"].shape == (2, 1, STAGE1_MASK_SIZE, STAGE1_MASK_SIZE)
    assert _out["tile_logit"].shape == (2, 1)
    _loss, _ = stage1_criterion(_out, _m1, tile_targets=_y1, sample_weights=_w1)
    assert torch.isfinite(_loss), f"Non-finite loss for {_tag}"
    _loss.backward()
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() for p in _mdl.parameters()
    ), f"Missing/non-finite grads for {_tag}"
    _mdl.zero_grad(set_to_none=True)
    _dry_s1[_tag] = float(_loss.item())

_x2 = torch.randn(4, 3, STAGE2_PATCH_SIZE, STAGE2_PATCH_SIZE, device=DEVICE)
_x2c = torch.randn(4, 3, STAGE2_PATCH_SIZE, STAGE2_PATCH_SIZE, device=DEVICE)
_t2 = torch.randn(4, NUM_TAB_FEATURES, device=DEVICE)
_y2 = torch.tensor([1.0, 1.0, 0.0, 0.0], device=DEVICE)
_w2 = torch.tensor([2.5, 1.25, 1.2, 1.0], device=DEVICE)

_dry_s2 = {}
for _tag, _mdl in [("stage2a", stage2a_model), ("stage2b", stage2b_model)]:
    _mdl.train()
    _mdl.zero_grad(set_to_none=True)
    _out = _mdl(_x2, _x2c, _t2)
    assert _out["logit"].shape == (4, 1)
    assert _out["embedding"].shape == (4, 256)
    _loss = stage2_criterion(_out, _y2, sample_weights=_w2)
    assert torch.isfinite(_loss), f"Non-finite loss for {_tag}"
    _loss.backward()
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() for p in _mdl.parameters()
    ), f"Missing/non-finite grads for {_tag}"
    _mdl.zero_grad(set_to_none=True)
    _dry_s2[_tag] = float(_loss.item())

del _x1, _t1, _m1, _y1, _w1, _x2, _x2c, _t2, _y2, _w2, _out, _loss
if USE_CUDA:
    torch.cuda.empty_cache()

s1a_params = sum(p.numel() for p in stage1a_model.parameters())
s1b_params = sum(p.numel() for p in stage1b_model.parameters())
s2a_params = sum(p.numel() for p in stage2a_model.parameters())
s2b_params = sum(p.numel() for p in stage2b_model.parameters())

model_design_spec = {
    "device": str(DEVICE),
    "stage1a": {
        "architecture": "Stage1DualHeadUNetFPN",
        "pretrained_backbone": stage1a_model.backbone_name,
        "stage_indices": list(stage1a_model.stage_indices),
        "drop_path_rate": stage1a_model.drop_path_rate,
        "pretraining_dataset": "ImageNet-22k/1k (natural images via timm)",
        "camelyon16_overlap": "None (0% overlap with CAMELYON16 pathology slides)",
        "input_shape": [3, STAGE1_TILE_SIZE, STAGE1_TILE_SIZE],
        "tabular_features": FEATURE_COLS,
        "output_seg_shape": [1, STAGE1_MASK_SIZE, STAGE1_MASK_SIZE],
        "output_tile_shape": [1],
        "num_params": int(s1a_params),
        "loss": "IgnoreAwareFROCDetectionLoss(focal_alpha=0.70, focal_gamma=2.0, tversky_alpha=0.45, tversky_beta=0.55, tile_bce_weight=0.40, neg_fp_weight=0.50, per_tile_tversky=True, ignore_index=255)",
    },
    "stage1b": {
        "architecture": "Stage1DualHeadUNetFPN",
        "pretrained_backbone": stage1b_model.backbone_name,
        "stage_indices": list(stage1b_model.stage_indices),
        "drop_path_rate": stage1b_model.drop_path_rate,
        "pretraining_dataset": "ImageNet-21k/1k (natural images via timm)",
        "camelyon16_overlap": "None (0% overlap with CAMELYON16 pathology slides)",
        "input_shape": [3, STAGE1_TILE_SIZE, STAGE1_TILE_SIZE],
        "tabular_features": FEATURE_COLS,
        "output_seg_shape": [1, STAGE1_MASK_SIZE, STAGE1_MASK_SIZE],
        "output_tile_shape": [1],
        "num_params": int(s1b_params),
        "loss": "IgnoreAwareFROCDetectionLoss(focal_alpha=0.70, focal_gamma=2.0, tversky_alpha=0.45, tversky_beta=0.55, tile_bce_weight=0.40, neg_fp_weight=0.50, per_tile_tversky=True, ignore_index=255)",
    },
    "stage2a": {
        "architecture": "Stage2DualScaleVerifier",
        "pretrained_backbone_20x": stage2a_model.backbone_name,
        "pretrained_backbone_5x": stage2a_model.ctx_backbone_name,
        "pretraining_dataset": "ImageNet-21k/1k (natural images via timm)",
        "camelyon16_overlap": "None (0% overlap with CAMELYON16 pathology slides)",
        "input_shape_20x": [3, STAGE2_PATCH_SIZE, STAGE2_PATCH_SIZE],
        "input_shape_5x": [3, STAGE2_PATCH_SIZE, STAGE2_PATCH_SIZE],
        "tabular_features": FEATURE_COLS,
        "output_shape": [1],
        "num_params": int(s2a_params),
        "loss": "SampleWeightedFocalBCELoss(alpha=0.50, gamma=2.0, label_smoothing=0.02)",
    },
    "stage2b": {
        "architecture": "Stage2DualScaleVerifier",
        "pretrained_backbone_20x": stage2b_model.backbone_name,
        "pretrained_backbone_5x": stage2b_model.ctx_backbone_name,
        "pretraining_dataset": "ImageNet-22k/1k (natural images via timm)",
        "camelyon16_overlap": "None (0% overlap with CAMELYON16 pathology slides)",
        "input_shape_20x": [3, STAGE2_PATCH_SIZE, STAGE2_PATCH_SIZE],
        "input_shape_5x": [3, STAGE2_PATCH_SIZE, STAGE2_PATCH_SIZE],
        "tabular_features": FEATURE_COLS,
        "output_shape": [1],
        "num_params": int(s2b_params),
        "loss": "SampleWeightedFocalBCELoss(alpha=0.50, gamma=2.0, label_smoothing=0.02)",
    },
}

with open(WORKING_DIR / "model_design_spec.json", "w") as f:
    json.dump(model_design_spec, f, indent=2)

print(
    f"[Step 2] All 4 models verified on {DEVICE} | "
    f"S1A={stage1a_model.backbone_name} ({s1a_params/1e6:.2f}M, loss={_dry_s1['stage1a']:.4f}) | "
    f"S1B={stage1b_model.backbone_name} ({s1b_params/1e6:.2f}M, loss={_dry_s1['stage1b']:.4f}) | "
    f"S2A={stage2a_model.backbone_name}+{stage2a_model.ctx_backbone_name} ({s2a_params/1e6:.2f}M, loss={_dry_s2['stage2a']:.4f}) | "
    f"S2B={stage2b_model.backbone_name}+{stage2b_model.ctx_backbone_name} ({s2b_params/1e6:.2f}M, loss={_dry_s2['stage2b']:.4f}) | "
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


S1A_MEAN, S1A_STD = _resolve_encoder_norm(stage1a_model.encoder)
S1B_MEAN, S1B_STD = _resolve_encoder_norm(stage1b_model.encoder)
S2A_MEAN, S2A_STD = _resolve_encoder_norm(stage2a_model.encoder)
S2B_MEAN, S2B_STD = _resolve_encoder_norm(stage2b_model.encoder)
CTX_MEAN, CTX_STD = _resolve_encoder_norm(stage2a_model.ctx_encoder)
S1_MEAN, S1_STD = S1A_MEAN, S1A_STD
S2_MEAN, S2_STD = S2A_MEAN, S2A_STD
print(
    f"[Step 3] Runtime ready | device={DEVICE} | amp={AMP_DTYPE} | "
    f"S1A={S1A_MEAN}/{S1A_STD} | S1B={S1B_MEAN}/{S1B_STD} | "
    f"S2A={S2A_MEAN}/{S2A_STD} | S2B={S2B_MEAN}/{S2B_STD} | CTX={CTX_MEAN}/{CTX_STD}"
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


def _apply_d4_symmetry(img, mask=None, rng=None, img2=None):
    """Exact dihedral D4 augmentation (90-deg rotations + flips) for pathology tiles/pairs."""
    k = int(rng.randint(0, 4))
    if k > 0:
        img = np.rot90(img, k)
        if mask is not None:
            mask = np.rot90(mask, k)
        if img2 is not None:
            img2 = np.rot90(img2, k)
    if rng.rand() < 0.5:
        img = np.fliplr(img)
        if mask is not None:
            mask = np.fliplr(mask)
        if img2 is not None:
            img2 = np.fliplr(img2)
    if rng.rand() < 0.5:
        img = np.flipud(img)
        if mask is not None:
            mask = np.flipud(mask)
        if img2 is not None:
            img2 = np.flipud(img2)
    img = np.ascontiguousarray(img)
    if mask is not None:
        mask = np.ascontiguousarray(mask)
    if img2 is not None:
        img2 = np.ascontiguousarray(img2)
        return img, img2
    return img, mask


def _apply_pathology_photometric(
    img,
    decomposer,
    rng,
    he_prob=0.80,
    alpha_range=0.25,
    beta_range=0.08,
    cutout_prob=0.0,
):
    """Stronger H&E optical-density stain perturbation + cross-center color/blur jitter."""
    if rng.rand() < he_prob:
        img = decomposer.augment_he(
            img, rng=rng, alpha_range=alpha_range, beta_range=beta_range
        )
    if rng.rand() < 0.60:
        alpha = float(rng.uniform(0.84, 1.16))
        beta = float(rng.uniform(-16.0, 16.0))
        img = np.clip(img.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(
            np.uint8
        )
    if rng.rand() < 0.35:
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + float(rng.uniform(-7.0, 7.0))) % 180.0
        hsv[..., 1] = np.clip(hsv[..., 1] * float(rng.uniform(0.82, 1.18)), 0.0, 255.0)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    if rng.rand() < 0.20:
        img = cv2.GaussianBlur(img, (3, 3), sigmaX=float(rng.uniform(0.3, 1.0)))
    if cutout_prob > 0.0 and rng.rand() < cutout_prob:
        h, w = img.shape[:2]
        ch = int(rng.randint(max(12, h // 10), max(16, h // 5)))
        cw = int(rng.randint(max(12, w // 10), max(16, w // 5)))
        y0 = int(rng.randint(0, max(1, h - ch)))
        x0 = int(rng.randint(0, max(1, w - cw)))
        img = img.copy()
        img[y0 : y0 + ch, x0 : x0 + cw] = int(rng.randint(215, 248))
    return img


def _apply_paired_pathology_photometric(
    rgb, ctx_rgb, decomposer, rng, he_prob=0.75, cutout_prob=0.18
):
    """Apply consistent H&E stain/color augmentation to paired 20x and 5x patches."""
    if rng.rand() < he_prob:
        a = rng.uniform(0.76, 1.24, size=(2,)).astype(np.float32)
        b = rng.uniform(-0.07, 0.07, size=(2,)).astype(np.float32)
        M = np.eye(3, dtype=np.float32) + (decomposer.W_pinv.T * (a - 1.0)) @ decomposer.W.T
        shift = (b @ decomposer.W.T).astype(np.float32)
        rgb = decomposer.od_to_rgb(decomposer.rgb_to_od(rgb) @ M + shift)
        ctx_rgb = decomposer.od_to_rgb(decomposer.rgb_to_od(ctx_rgb) @ M + shift)
    if rng.rand() < 0.55:
        alpha = float(rng.uniform(0.86, 1.14))
        beta = float(rng.uniform(-14.0, 14.0))
        rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)
        ctx_rgb = np.clip(ctx_rgb.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(
            np.uint8
        )
    if rng.rand() < 0.25:
        dh = float(rng.uniform(-6.0, 6.0))
        ds = float(rng.uniform(0.85, 1.15))
        for is_ctx, arr in ((False, rgb), (True, ctx_rgb)):
            hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[..., 0] = (hsv[..., 0] + dh) % 180.0
            hsv[..., 1] = np.clip(hsv[..., 1] * ds, 0.0, 255.0)
            out_arr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
            if is_ctx:
                ctx_rgb = out_arr
            else:
                rgb = out_arr
    if rng.rand() < 0.15:
        sig = float(rng.uniform(0.3, 0.9))
        rgb = cv2.GaussianBlur(rgb, (3, 3), sigmaX=sig)
        ctx_rgb = cv2.GaussianBlur(ctx_rgb, (3, 3), sigmaX=sig)
    if cutout_prob > 0.0 and rng.rand() < cutout_prob:
        h, w = rgb.shape[:2]
        ch = int(rng.randint(max(12, h // 10), max(16, h // 5)))
        cw = int(rng.randint(max(12, w // 10), max(16, w // 5)))
        y0 = int(rng.randint(0, max(1, h - ch)))
        x0 = int(rng.randint(0, max(1, w - cw)))
        rgb = rgb.copy()
        rgb[y0 : y0 + ch, x0 : x0 + cw] = int(rng.randint(215, 248))
    return rgb, ctx_rgb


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
                rgb,
                self.decomposer,
                rng=rng,
                he_prob=0.80,
                alpha_range=0.25,
                beta_range=0.08,
                cutout_prob=0.10,
            )
            if rng.rand() < 0.12:
                tab[:] = 0.0
            else:
                tab = tab + rng.normal(0.0, 0.06, size=tab.shape).astype(np.float32)

        x = _normalize_img_to_tensor(rgb, self.mean, self.std)
        m = torch.from_numpy(mask.astype(np.int64))
        t = torch.from_numpy(np.clip(tab, -6.0, 6.0))
        y = torch.tensor(self.tile_targets[idx], dtype=torch.float32)
        w = torch.tensor(self.sample_weights[idx], dtype=torch.float32)
        return x, t, m, y, w


class Stage2DualScaleDataset(Dataset):
    """Dataset for Stage-2 paired 20x cellular (256x256) + 5x context (256x256) patches."""

    def __init__(
        self, df, working_dir, mean, std, ctx_mean, ctx_std, decomposer, is_train=True
    ):
        self.img_paths = [str(working_dir / p) for p in df["img_path"].tolist()]
        self.ctx_paths = [str(working_dir / p) for p in df["ctx_path"].tolist()]
        self.tab_feats = df[Z_FEATURE_COLS].values.astype(np.float32)
        self.labels = df["label"].values.astype(np.float32)
        self.sample_weights = df["sample_weight"].values.astype(np.float32)
        self.mean = mean
        self.std = std
        self.ctx_mean = ctx_mean
        self.ctx_std = ctx_std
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

        cbgr = cv2.imread(self.ctx_paths[idx], cv2.IMREAD_COLOR)
        if cbgr is None:
            ctx_rgb = np.full(
                (STAGE2_PATCH_SIZE, STAGE2_PATCH_SIZE, 3), 245, dtype=np.uint8
            )
        else:
            ctx_rgb = cv2.cvtColor(cbgr, cv2.COLOR_BGR2RGB)

        tab = self.tab_feats[idx].copy()
        if self.is_train:
            rng = np.random
            rgb, ctx_rgb = _apply_d4_symmetry(rgb, None, rng=rng, img2=ctx_rgb)
            rgb, ctx_rgb = _apply_paired_pathology_photometric(
                rgb, ctx_rgb, self.decomposer, rng=rng, he_prob=0.75, cutout_prob=0.18
            )
            if rng.rand() < 0.12:
                tab[:] = 0.0
            else:
                tab = tab + rng.normal(0.0, 0.06, size=tab.shape).astype(np.float32)

        x = _normalize_img_to_tensor(rgb, self.mean, self.std)
        x_ctx = _normalize_img_to_tensor(ctx_rgb, self.ctx_mean, self.ctx_std)
        t = torch.from_numpy(np.clip(tab, -6.0, 6.0))
        y = torch.tensor(self.labels[idx], dtype=torch.float32)
        w = torch.tensor(self.sample_weights[idx], dtype=torch.float32)
        return x, x_ctx, t, y, w


Stage2PatchDataset = Stage2DualScaleDataset


# -----------------------------------------------------------------------------
# Shared Slide-Level Helpers & GPU-Lock (used by HNM Mining & Inference)
# -----------------------------------------------------------------------------
S1_BATCH_SIZE = 16
S2_BATCH_SIZE = 48
TRAIN_NUM_WORKERS = 6

tissue_tiles_by_slide = {
    sid: grp.reset_index(drop=True) for sid, grp in tissue_tiles_df.groupby("slide_id")
}
_GPU_LOCK = threading.Lock()

S1A_MEAN_T = torch.tensor(S1A_MEAN, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
S1A_STD_T = torch.tensor(S1A_STD, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
S1B_MEAN_T = torch.tensor(S1B_MEAN, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
S1B_STD_T = torch.tensor(S1B_STD, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
S2A_MEAN_T = torch.tensor(S2A_MEAN, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
S2A_STD_T = torch.tensor(S2A_STD, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
S2B_MEAN_T = torch.tensor(S2B_MEAN, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
S2B_STD_T = torch.tensor(S2B_STD, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
CTX_MEAN_T = torch.tensor(CTX_MEAN, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
CTX_STD_T = torch.tensor(CTX_STD, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)


def _zscore_features(feats_dict, stage_key):
    stats = feature_scaler_stats[stage_key]
    vec = np.empty(NUM_TAB_FEATURES, dtype=np.float32)
    for i, col in enumerate(FEATURE_COLS):
        mu = float(stats[col]["mean"])
        sd = float(stats[col]["std"])
        vec[i] = float(np.clip((float(feats_dict[col]) - mu) / sd, -6.0, 6.0))
    return vec


def _zscore_dict(feats_dict, stage_key):
    stats = feature_scaler_stats[stage_key]
    out = {}
    for col in FEATURE_COLS:
        mu = float(stats[col]["mean"])
        sd = float(stats[col]["std"])
        out[f"{col}_z"] = round(float((float(feats_dict[col]) - mu) / sd), 4)
    return out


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


# -----------------------------------------------------------------------------
# Reusable Stage-1 & Stage-2 Training Routines (bfloat16 AMP, EMA, Early Stop)
# -----------------------------------------------------------------------------
@torch.no_grad()
def evaluate_stage1_internal(model, loader):
    """Evaluate Stage-1 on slide-disjoint internal monitor set (global + per-tile positive Dice)."""
    model.eval()
    total_loss = 0.0
    n_samples = 0
    tp_sum = 0.0
    fp_sum = 0.0
    fn_sum = 0.0
    pos_tile_dices = []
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

        tp_i = (pred_bin & tgt_bin).float().sum(dim=(1, 2))
        fp_i = (pred_bin & (~tgt_bin) & valid).float().sum(dim=(1, 2))
        fn_i = ((~pred_bin) & tgt_bin).float().sum(dim=(1, 2))
        t_sum_i = tgt_bin.float().sum(dim=(1, 2))

        tp_sum += float(tp_i.sum().item())
        fp_sum += float(fp_i.sum().item())
        fn_sum += float(fn_i.sum().item())

        pos_m = t_sum_i > 0.5
        if pos_m.any():
            d_i = (2.0 * tp_i[pos_m] + 1.0) / (
                2.0 * tp_i[pos_m] + fp_i[pos_m] + fn_i[pos_m] + 1.0
            )
            pos_tile_dices.append(d_i.cpu().numpy())

        tile_p = torch.sigmoid(out["tile_logit"].squeeze(1).float())
        seg_max = seg_probs.flatten(1).max(dim=1).values
        comb_p = 0.5 * tile_p + 0.5 * seg_max
        all_tile_y.append(y_tile.cpu().numpy())
        all_tile_p.append(comb_p.cpu().numpy())

    val_loss = total_loss / max(1, n_samples)
    val_dice = (2.0 * tp_sum + 1.0) / (2.0 * tp_sum + fp_sum + fn_sum + 1.0)
    val_pos_dice = (
        float(np.concatenate(pos_tile_dices).mean())
        if len(pos_tile_dices) > 0
        else val_dice
    )
    y_arr = np.concatenate(all_tile_y)
    p_arr = np.concatenate(all_tile_p)
    if len(np.unique(y_arr)) > 1:
        val_auc = float(roc_auc_score(y_arr, p_arr))
        val_ap = float(average_precision_score(y_arr, p_arr))
    else:
        val_auc, val_ap = 0.5, 0.5
    score = 0.25 * val_dice + 0.35 * val_pos_dice + 0.20 * val_auc + 0.20 * val_ap
    return val_loss, val_dice, val_pos_dice, val_auc, val_ap, score


def train_stage1_model(
    model,
    tr_df,
    iv_df,
    mean,
    std,
    ckpt_path,
    tag,
    epochs,
    backbone_lr=1.4e-4,
    head_lr=5.5e-4,
    warmup_epochs=1,
    patience=3,
    min_epochs=4,
):
    """Train or fine-tune a Stage-1 dense segmentation model strictly on split=train."""
    tr_ds = Stage1TileDataset(
        tr_df, WORKING_DIR, mean, std, stain_decomposer, is_train=True
    )
    iv_ds = Stage1TileDataset(
        iv_df, WORKING_DIR, mean, std, stain_decomposer, is_train=False
    )

    sampler_weights = np.sqrt(
        np.clip(tr_df["sample_weight"].values.astype(np.float64), 1.0, 3.0)
    )
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(sampler_weights),
        num_samples=len(tr_ds),
        replacement=True,
    )
    tr_loader = DataLoader(
        tr_ds,
        batch_size=S1_BATCH_SIZE,
        sampler=sampler,
        num_workers=TRAIN_NUM_WORKERS,
        pin_memory=USE_CUDA,
        drop_last=True,
        persistent_workers=(TRAIN_NUM_WORKERS > 0),
        worker_init_fn=_worker_init_fn,
    )
    iv_loader = DataLoader(
        iv_ds,
        batch_size=S1_BATCH_SIZE * 2,
        shuffle=False,
        num_workers=TRAIN_NUM_WORKERS,
        pin_memory=USE_CUDA,
        persistent_workers=(TRAIN_NUM_WORKERS > 0),
    )

    optimizer = build_differential_adamw(
        model, backbone_lr=backbone_lr, head_lr=head_lr, weight_decay=2.0e-2
    )
    scheduler = build_cosine_warmup_scheduler(
        optimizer, total_epochs=epochs, warmup_epochs=warmup_epochs, min_lr_ratio=0.05
    )
    ema = ModelEMA(model, decay=0.992)
    scaler = torch.amp.GradScaler(AMP_DEVICE_TYPE, enabled=USE_GRAD_SCALER)

    best_score = -1.0
    no_improve = 0
    global_step = 0

    print(
        f"[Step 3] Training {tag} ({model.backbone_name}) | tr={len(tr_df)} | iv={len(iv_df)} | epochs={epochs}"
    )
    for epoch in range(epochs):
        t_ep = time.time()
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0

        for x, tab, mask, y_tile, sw in tr_loader:
            x = x.to(DEVICE, non_blocking=True)
            tab = tab.to(DEVICE, non_blocking=True)
            mask = mask.to(DEVICE, non_blocking=True)
            y_tile = y_tile.to(DEVICE, non_blocking=True)
            sw = sw.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(AMP_DEVICE_TYPE, dtype=AMP_DTYPE, enabled=USE_CUDA):
                out = model(x, tab)
                loss, _ = stage1_criterion(
                    out, mask, tile_targets=y_tile, sample_weights=sw
                )

            if USE_GRAD_SCALER:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

            global_step += 1
            ema.decay = min(0.992, (1.0 + global_step) / (10.0 + global_step))
            ema.update(model)

            bs = x.shape[0]
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs

        scheduler.step()
        tr_loss = tr_loss_sum / max(1, tr_n)

        r_loss, r_dice, r_pdice, r_auc, r_ap, r_score = evaluate_stage1_internal(
            model, iv_loader
        )
        if epoch >= 1:
            e_loss, e_dice, e_pdice, e_auc, e_ap, e_score = evaluate_stage1_internal(
                ema.ema, iv_loader
            )
        else:
            e_loss, e_dice, e_pdice, e_auc, e_ap, e_score = (
                r_loss,
                r_dice,
                r_pdice,
                r_auc,
                r_ap,
                -1.0,
            )

        if e_score >= r_score:
            cur_score, cur_dice, cur_pdice, cur_auc, cur_ap, cur_loss, cur_tag = (
                e_score,
                e_dice,
                e_pdice,
                e_auc,
                e_ap,
                e_loss,
                "ema",
            )
            cur_state = ema.ema.state_dict()
        else:
            cur_score, cur_dice, cur_pdice, cur_auc, cur_ap, cur_loss, cur_tag = (
                r_score,
                r_dice,
                r_pdice,
                r_auc,
                r_ap,
                r_loss,
                "raw",
            )
            cur_state = model.state_dict()

        improved = ""
        if cur_score > best_score + 1e-4:
            best_score = cur_score
            no_improve = 0
            torch.save(cur_state, ckpt_path)
            improved = " *"
        else:
            no_improve += 1

        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"[{tag} Ep {epoch+1:02d}/{epochs}] lr={lr_now:.2e} | tr_loss={tr_loss:.4f} | "
            f"iv_loss={cur_loss:.4f} | iv_dice={cur_dice:.4f} | iv_pdice={cur_pdice:.4f} | "
            f"iv_auc={cur_auc:.4f} | iv_ap={cur_ap:.4f} | iv_score={cur_score:.4f} ({cur_tag}) | {time.time()-t_ep:.1f}s{improved}"
        )

        if epoch + 1 >= min_epochs and no_improve >= patience:
            print(f"[{tag}] Early stopping triggered at epoch {epoch+1}.")
            break

    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.eval()
    del ema, optimizer, scheduler, tr_loader, iv_loader, tr_ds, iv_ds
    if USE_CUDA:
        torch.cuda.empty_cache()
    return best_score


@torch.no_grad()
def evaluate_stage2_internal(model, loader):
    """Evaluate dual-scale Stage-2 verifier on slide-disjoint internal monitor patches."""
    model.eval()
    total_loss = 0.0
    n_samples = 0
    all_y = []
    all_p = []

    for x, x_ctx, tab, y, sw in loader:
        x = x.to(DEVICE, non_blocking=True)
        x_ctx = x_ctx.to(DEVICE, non_blocking=True)
        tab = tab.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)
        sw = sw.to(DEVICE, non_blocking=True)

        with torch.amp.autocast(AMP_DEVICE_TYPE, dtype=AMP_DTYPE, enabled=USE_CUDA):
            out = model(x, x_ctx, tab)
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
    score = 0.45 * val_auc + 0.55 * val_ap
    return val_loss, val_auc, val_ap, score


def train_stage2_model(
    model,
    tr_df,
    iv_df,
    mean,
    std,
    ctx_mean,
    ctx_std,
    ckpt_path,
    tag,
    epochs,
    backbone_lr=1.2e-4,
    head_lr=5.0e-4,
    warmup_epochs=1,
    patience=3,
    min_epochs=4,
):
    """Train a dual-scale Stage-2 verifier (20x + 5x + tabular) strictly on split=train."""
    tr_ds = Stage2DualScaleDataset(
        tr_df, WORKING_DIR, mean, std, ctx_mean, ctx_std, stain_decomposer, is_train=True
    )
    iv_ds = Stage2DualScaleDataset(
        iv_df,
        WORKING_DIR,
        mean,
        std,
        ctx_mean,
        ctx_std,
        stain_decomposer,
        is_train=False,
    )

    sampler_weights = np.sqrt(
        np.clip(tr_df["sample_weight"].values.astype(np.float64), 1.0, 2.5)
    )
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(sampler_weights),
        num_samples=len(tr_ds),
        replacement=True,
    )
    tr_loader = DataLoader(
        tr_ds,
        batch_size=S2_BATCH_SIZE,
        sampler=sampler,
        num_workers=TRAIN_NUM_WORKERS,
        pin_memory=USE_CUDA,
        drop_last=True,
        persistent_workers=(TRAIN_NUM_WORKERS > 0),
        worker_init_fn=_worker_init_fn,
    )
    iv_loader = DataLoader(
        iv_ds,
        batch_size=S2_BATCH_SIZE * 2,
        shuffle=False,
        num_workers=TRAIN_NUM_WORKERS,
        pin_memory=USE_CUDA,
        persistent_workers=(TRAIN_NUM_WORKERS > 0),
    )

    optimizer = build_differential_adamw(
        model, backbone_lr=backbone_lr, head_lr=head_lr, weight_decay=2.0e-2
    )
    scheduler = build_cosine_warmup_scheduler(
        optimizer, total_epochs=epochs, warmup_epochs=warmup_epochs, min_lr_ratio=0.05
    )
    ema = ModelEMA(model, decay=0.994)
    scaler = torch.amp.GradScaler(AMP_DEVICE_TYPE, enabled=USE_GRAD_SCALER)

    best_score = -1.0
    no_improve = 0
    global_step = 0

    print(
        f"[Step 3] Training {tag} ({model.backbone_name}+{model.ctx_backbone_name}) | "
        f"tr={len(tr_df)} | iv={len(iv_df)} | epochs={epochs}"
    )
    for epoch in range(epochs):
        t_ep = time.time()
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0

        for x, x_ctx, tab, y, sw in tr_loader:
            x = x.to(DEVICE, non_blocking=True)
            x_ctx = x_ctx.to(DEVICE, non_blocking=True)
            tab = tab.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)
            sw = sw.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(AMP_DEVICE_TYPE, dtype=AMP_DTYPE, enabled=USE_CUDA):
                out = model(x, x_ctx, tab)
                loss = stage2_criterion(out, y, sample_weights=sw)

            if USE_GRAD_SCALER:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

            global_step += 1
            ema.decay = min(0.994, (1.0 + global_step) / (10.0 + global_step))
            ema.update(model)

            bs = x.shape[0]
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs

        scheduler.step()
        tr_loss = tr_loss_sum / max(1, tr_n)

        r_loss, r_auc, r_ap, r_score = evaluate_stage2_internal(model, iv_loader)
        if epoch >= 1:
            e_loss, e_auc, e_ap, e_score = evaluate_stage2_internal(ema.ema, iv_loader)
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
            cur_state = ema.ema.state_dict()
        else:
            cur_score, cur_auc, cur_ap, cur_loss, cur_tag = (
                r_score,
                r_auc,
                r_ap,
                r_loss,
                "raw",
            )
            cur_state = model.state_dict()

        improved = ""
        if cur_score > best_score + 1e-4:
            best_score = cur_score
            no_improve = 0
            torch.save(cur_state, ckpt_path)
            improved = " *"
        else:
            no_improve += 1

        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"[{tag} Ep {epoch+1:02d}/{epochs}] lr={lr_now:.2e} | tr_loss={tr_loss:.4f} | "
            f"iv_loss={cur_loss:.4f} | iv_auc={cur_auc:.4f} | iv_ap={cur_ap:.4f} | "
            f"iv_score={cur_score:.4f} ({cur_tag}) | {time.time()-t_ep:.1f}s{improved}"
        )

        if epoch + 1 >= min_epochs and no_improve >= patience:
            print(f"[{tag}] Early stopping triggered at epoch {epoch+1}.")
            break

    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.eval()
    del ema, optimizer, scheduler, tr_loader, iv_loader, tr_ds, iv_ds
    if USE_CUDA:
        torch.cuda.empty_cache()
    return best_score


# -----------------------------------------------------------------------------
# Round 1: Train Stage-1A on Base Dataset
# -----------------------------------------------------------------------------
S1A_R1_PATH = WORKING_DIR / "stage1a_r1_best.pt"
train_stage1_model(
    model=stage1a_model,
    tr_df=s1_tr_df,
    iv_df=s1_iv_df,
    mean=S1A_MEAN,
    std=S1A_STD,
    ckpt_path=S1A_R1_PATH,
    tag="Stage-1A-R1",
    epochs=STAGE1_R1_EPOCHS,
    backbone_lr=1.4e-4,
    head_lr=5.5e-4,
    warmup_epochs=1,
    patience=3,
    min_epochs=4,
)

# -----------------------------------------------------------------------------
# Leak-Free Hard-Negative Mining Strictly on Clean split=train Slides
# (124 normal + 72 complete positive; NEVER partial, validation, or test slides)
# -----------------------------------------------------------------------------
HNM_S1_PROB_THRESH = 0.20
HNM_S2_PROB_THRESH = 0.14
HNM_MAX_S1_PER_SLIDE = 10
HNM_MAX_S2_PER_SLIDE = 22
HNM_MAX_NORMAL_TILES = 300
HNM_MAX_POS_TILES = 400
HNM_CHUNK = 128
HNM_GPU_BS = 48
HNM_WORKERS = 14


@torch.no_grad()
def _run_s1a_hnm_chunk(rgb_list, tab_list):
    """Fast GPU inference of Round-1 Stage-1A for hard-negative mining."""
    n = len(rgb_list)
    u8 = np.stack(rgb_list, axis=0)
    tab_arr = np.stack(tab_list, axis=0).astype(np.float32)
    seg_out = np.empty((n, STAGE1_MASK_SIZE, STAGE1_MASK_SIZE), dtype=np.float32)
    tile_out = np.empty((n,), dtype=np.float32)

    with _GPU_LOCK:
        stage1a_model.eval()
        for start in range(0, n, HNM_GPU_BS):
            end = min(n, start + HNM_GPU_BS)
            x01 = (
                torch.from_numpy(u8[start:end])
                .to(DEVICE, non_blocking=True)
                .permute(0, 3, 1, 2)
                .float()
                .mul_(1.0 / 255.0)
            )
            xb = (x01 - S1A_MEAN_T) / S1A_STD_T
            tb = torch.from_numpy(tab_arr[start:end]).to(DEVICE, non_blocking=True)
            with torch.amp.autocast(AMP_DEVICE_TYPE, dtype=AMP_DTYPE, enabled=USE_CUDA):
                out = stage1a_model(xb, tb)
                sp = torch.sigmoid(out["seg_logits"].squeeze(1).float())
                tp = torch.sigmoid(out["tile_logit"].squeeze(1).float())
            seg_out[start:end] = sp.cpu().numpy()
            tile_out[start:end] = tp.cpu().numpy()
    return seg_out, tile_out


def mine_hard_negatives_for_clean_train_slide(row_dict):
    """
    Scan one clean split=train slide (normal or complete positive) with Round-1
    Stage-1A and mine both Stage-1 FP tiles and paired 20x+5x Stage-2 FP patches
    strictly >160um outside all tumor polygons within a single RemoteWSIReader session.
    """
    sid = row_dict["slide_id"]
    label = int(row_dict["label"])
    ann_status = str(row_dict["annotation_status"])
    center_id = int(row_dict["center_id"])
    assert ann_status != "partial", f"Refusing HNM on partial slide {sid}!"

    meta = slide_meta_map[sid]
    lvls = slide_levels_map[sid]
    level0_w = int(meta["level0_w"])
    level0_h = int(meta["level0_h"])
    mpp_x = float(meta["mpp_x"])

    s1_info = lvls[int(meta["stage1_lvl"])]
    ctx_info = lvls[int(meta["ctx_lvl"])]
    s2_info = lvls[int(meta["stage2_lvl"])]
    s1_lvl = int(s1_info["level_idx"])
    s1_sx, s1_sy = float(s1_info["downsample_x"]), float(s1_info["downsample_y"])
    s1_tw, s1_th = max(1, int(s1_info["tile_w"])), max(1, int(s1_info["tile_h"]))

    ctx_lvl = int(ctx_info["level_idx"])
    ctx_sx, ctx_sy = float(ctx_info["downsample_x"]), float(ctx_info["downsample_y"])

    s2_lvl = int(s2_info["level_idx"])
    s2_w, s2_h = int(s2_info["width"]), int(s2_info["height"])
    s2_sx, s2_sy = float(s2_info["downsample_x"]), float(s2_info["downsample_y"])
    s2_tw, s2_th = max(1, int(s2_info["tile_w"])), max(1, int(s2_info["tile_h"]))

    tiles_df = tissue_tiles_by_slide.get(sid, None)
    if tiles_df is None or len(tiles_df) == 0:
        return sid, [], []

    # Cap Level-2 HNM scans to top highest tissue/hematoxylin tiles for runtime budget
    max_hnm_tiles = HNM_MAX_NORMAL_TILES if label == 0 else HNM_MAX_POS_TILES
    if len(tiles_df) > max_hnm_tiles:
        prio = tiles_df["tissue_frac"].values * (0.4 + tiles_df["hem_p90"].values)
        top_idx = np.argpartition(prio, -max_hnm_tiles)[-max_hnm_tiles:]
        tiles_df = tiles_df.iloc[top_idx].reset_index(drop=True)

    t_polys = train_polygons[sid]["tumor"] if (label == 1 and sid in train_polygons) else []
    _, bdist_thumb = _load_slide_tissue_and_bdist(sid)

    tiles_sorted = tiles_df.assign(
        _tr=tiles_df["y_lvl"] // s1_th, _tc=tiles_df["x_lvl"] // s1_tw
    ).sort_values(["_tr", "_tc"])
    tile_coords = list(
        zip(
            tiles_sorted["x_lvl"].astype(int).tolist(),
            tiles_sorted["y_lvl"].astype(int).tolist(),
        )
    )

    fp_s1_pool = []
    fp_s2_peaks = []
    tile_w0 = STAGE1_TILE_SIZE * s1_sx
    tile_h0 = STAGE1_TILE_SIZE * s1_sy
    mask_to_l0_x = tile_w0 / float(STAGE1_MASK_SIZE)
    mask_to_l0_y = tile_h0 / float(STAGE1_MASK_SIZE)

    hnm_s1_records = []
    hnm_s2_records = []

    with RemoteWSIReader(
        meta["image_uri"], file_size=int(meta["image_size_bytes"]), tile_cache_size=192
    ) as reader:
        for start in range(0, len(tile_coords), HNM_CHUNK):
            chunk_coords = tile_coords[start : start + HNM_CHUNK]
            reader.prefetch_regions(
                s1_lvl,
                [(xl, yl, STAGE1_TILE_SIZE, STAGE1_TILE_SIZE) for xl, yl in chunk_coords],
            )
            rgb_list = []
            tab_list = []
            feats_list = []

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
                feats_list.append(feats)

            seg_probs, tile_probs = _run_s1a_hnm_chunk(rgb_list, tab_list)

            for (xl, yl), rgb, feats, sp, tp in zip(
                chunk_coords, rgb_list, feats_list, seg_probs, tile_probs
            ):
                sp_max = float(sp.max())
                fp_score = 0.65 * sp_max + 0.35 * float(tp)
                if sp_max < HNM_S2_PROB_THRESH and fp_score < HNM_S2_PROB_THRESH:
                    continue

                x0_tile = xl * s1_sx
                y0_tile = yl * s1_sy

                # Stage-1 hard-negative tile candidate (entire tile strictly >160um from tumor)
                if sp_max >= HNM_S1_PROB_THRESH or fp_score >= HNM_S1_PROB_THRESH:
                    if feats["tissue_frac"] >= 0.05 and is_outside_tumor_with_margin(
                        x0_tile,
                        y0_tile,
                        t_polys,
                        margin_um=160.0,
                        mpp=mpp_x,
                        box_wh=(tile_w0, tile_h0),
                    ):
                        fp_s1_pool.append((fp_score, xl, yl, rgb.copy(), feats))

                # Stage-2 hard-negative peak(s) inside this tile (strictly >160um from tumor)
                if sp_max >= HNM_S2_PROB_THRESH:
                    flat_idx = int(np.argmax(sp))
                    my, mx = divmod(flat_idx, STAGE1_MASK_SIZE)
                    px0 = x0_tile + (mx + 0.5) * mask_to_l0_x
                    py0 = y0_tile + (my + 0.5) * mask_to_l0_y
                    if is_outside_tumor_with_margin(
                        px0, py0, t_polys, margin_um=160.0, mpp=mpp_x
                    ):
                        fp_s2_peaks.append((sp_max, px0, py0))

                    # Optional second distinct FP peak inside the same tile
                    if sp_max >= 0.30:
                        sp2 = sp.copy()
                        sp2[
                            max(0, my - 32) : min(STAGE1_MASK_SIZE, my + 32),
                            max(0, mx - 32) : min(STAGE1_MASK_SIZE, mx + 32),
                        ] = 0.0
                        sp2_max = float(sp2.max())
                        if sp2_max >= 0.25:
                            f2 = int(np.argmax(sp2))
                            my2, mx2 = divmod(f2, STAGE1_MASK_SIZE)
                            px0_2 = x0_tile + (mx2 + 0.5) * mask_to_l0_x
                            py0_2 = y0_tile + (my2 + 0.5) * mask_to_l0_y
                            if is_outside_tumor_with_margin(
                                px0_2, py0_2, t_polys, margin_um=160.0, mpp=mpp_x
                            ):
                                fp_s2_peaks.append((sp2_max, px0_2, py0_2))

        # Save top Stage-1 hard-negative tiles
        fp_s1_pool.sort(key=lambda t: t[0], reverse=True)
        zero_mask = np.zeros((STAGE1_MASK_SIZE, STAGE1_MASK_SIZE), dtype=np.uint8)
        for k, (fp_sc, xl, yl, rgb, feats) in enumerate(
            fp_s1_pool[:HNM_MAX_S1_PER_SLIDE]
        ):
            tname = f"{sid}_hnm_s1_{k:03d}"
            img_rel = f"hnm_s1_images/{tname}.jpg"
            msk_rel = f"hnm_s1_masks/{tname}.png"
            cv2.imwrite(
                str(WORKING_DIR / img_rel),
                cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), 95],
            )
            cv2.imwrite(str(WORKING_DIR / msk_rel), zero_mask)
            hnm_s1_records.append(
                {
                    "tile_id": tname,
                    "slide_id": sid,
                    "split": "train",
                    "center_id": center_id,
                    "annotation_status": ann_status,
                    "slide_label": label,
                    "tile_type": "hnm_fp_tile",
                    "has_tumor": 0,
                    "has_micro": 0,
                    "tumor_frac": 0.0,
                    "ignore_frac": 0.0,
                    "sample_weight": 1.85,
                    "x_lvl": int(xl),
                    "y_lvl": int(yl),
                    "level_idx": s1_lvl,
                    "img_path": img_rel,
                    "mask_path": msk_rel,
                    **feats,
                    **_zscore_dict(feats, "stage1"),
                }
            )

        # Deduplicate & extract top Stage-2 paired 20x + 5x hard-negative patches
        fp_s2_peaks.sort(key=lambda t: t[0], reverse=True)
        min_sep_px = 160.0 / max(mpp_x, 1e-4)
        chosen_peaks = []
        for sc, px0, py0 in fp_s2_peaks:
            if all(
                math.hypot(px0 - ax, py0 - ay) >= min_sep_px for _, ax, ay in chosen_peaks
            ):
                chosen_peaks.append((sc, px0, py0))
                if len(chosen_peaks) >= HNM_MAX_S2_PER_SLIDE:
                    break

        if chosen_peaks:
            s2_jobs = []
            for sc, px0, py0 in chosen_peaks:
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
                x_ctx = int(round(px0 / ctx_sx - STAGE2_PATCH_SIZE * 0.5))
                y_ctx = int(round(py0 / ctx_sy - STAGE2_PATCH_SIZE * 0.5))
                s2_jobs.append((sc, px0, py0, x2, y2, x_ctx, y_ctx))

            s2_jobs.sort(key=lambda j: (j[4] // s2_th, j[3] // s2_tw))
            reader.prefetch_regions(
                ctx_lvl,
                [
                    (j[5], j[6], STAGE2_PATCH_SIZE, STAGE2_PATCH_SIZE)
                    for j in s2_jobs
                ],
            )
            reader.prefetch_regions(
                s2_lvl,
                [
                    (j[3], j[4], STAGE2_PATCH_SIZE, STAGE2_PATCH_SIZE)
                    for j in s2_jobs
                ],
            )

            for k, (sc, px0, py0, x2, y2, x_ctx, y_ctx) in enumerate(s2_jobs):
                rgb2 = reader.read_region_level(
                    s2_lvl, x2, y2, STAGE2_PATCH_SIZE, STAGE2_PATCH_SIZE
                )
                bd = _lookup_border_dist(bdist_thumb, px0, py0, level0_w, level0_h)
                feats2 = compute_patch_stain_features(
                    rgb2, stain_decomposer, border_dist_val=bd
                )
                if feats2["tissue_frac"] < 0.08:
                    continue
                ctx_rgb = reader.read_region_level(
                    ctx_lvl, x_ctx, y_ctx, STAGE2_PATCH_SIZE, STAGE2_PATCH_SIZE
                )
                pname = f"{sid}_hnm_s2_{k:03d}"
                img_rel = f"hnm_s2_images/{pname}.jpg"
                ctx_rel = f"hnm_s2_ctx/{pname}_ctx.jpg"
                cv2.imwrite(
                    str(WORKING_DIR / img_rel),
                    cv2.cvtColor(rgb2, cv2.COLOR_RGB2BGR),
                    [int(cv2.IMWRITE_JPEG_QUALITY), 95],
                )
                cv2.imwrite(
                    str(WORKING_DIR / ctx_rel),
                    cv2.cvtColor(ctx_rgb, cv2.COLOR_RGB2BGR),
                    [int(cv2.IMWRITE_JPEG_QUALITY), 93],
                )
                hnm_s2_records.append(
                    {
                        "patch_id": pname,
                        "slide_id": sid,
                        "split": "train",
                        "center_id": center_id,
                        "annotation_status": ann_status,
                        "label": 0,
                        "patch_type": "hnm_fp_patch",
                        "lesion_category": "negative",
                        "sample_weight": 1.65,
                        "x_lvl": int(x2),
                        "y_lvl": int(y2),
                        "level_idx": s2_lvl,
                        "x0": int(round(px0)),
                        "y0": int(round(py0)),
                        "img_path": img_rel,
                        "ctx_path": ctx_rel,
                        **feats2,
                        **_zscore_dict(feats2, "stage2"),
                    }
                )

    return sid, hnm_s1_records, hnm_s2_records


t_hnm = time.time()
clean_train_records = clean_train_slides.to_dict("records")
assert all(r["annotation_status"] != "partial" for r in clean_train_records)
assert set(r["slide_id"] for r in clean_train_records).issubset(train_sids)
print(
    f"[Step 3] Running leak-free HNM scan on {len(clean_train_records)} clean split=train slides "
    f"(normal={(clean_train_slides['label']==0).sum()}, complete_pos={(clean_train_slides['label']==1).sum()})..."
)

hnm_s1_all = []
hnm_s2_all = []
hnm_failures = []

with ThreadPoolExecutor(max_workers=HNM_WORKERS) as ex:
    futs = {
        ex.submit(mine_hard_negatives_for_clean_train_slide, r): r["slide_id"]
        for r in clean_train_records
    }
    done = 0
    for fut in as_completed(futs):
        sid = futs[fut]
        try:
            _, s1_recs, s2_recs = fut.result()
            hnm_s1_all.extend(s1_recs)
            hnm_s2_all.extend(s2_recs)
        except Exception as e:
            hnm_failures.append((sid, str(e)))
        done += 1
        if done % 49 == 0 or done == len(clean_train_records):
            print(
                f"[HNM Scan] {done}/{len(clean_train_records)} clean train slides "
                f"({time.time()-t_hnm:.1f}s) | mined S1={len(hnm_s1_all)} | mined S2={len(hnm_s2_all)}"
            )

for sid, err in list(hnm_failures):
    rec = next(r for r in clean_train_records if r["slide_id"] == sid)
    _, s1_recs, s2_recs = mine_hard_negatives_for_clean_train_slide(rec)
    hnm_s1_all.extend(s1_recs)
    hnm_s2_all.extend(s2_recs)
    hnm_failures.remove((sid, err))

hnm_s1_df = (
    pd.DataFrame(hnm_s1_all)
    if len(hnm_s1_all) > 0
    else pd.DataFrame(columns=stage1_train_df.columns)
)
hnm_s2_df = (
    pd.DataFrame(hnm_s2_all)
    if len(hnm_s2_all) > 0
    else pd.DataFrame(columns=stage2_train_df.columns)
)

# Strict zero-leakage assertions on HNM datasets
if len(hnm_s1_df) > 0:
    assert set(hnm_s1_df["slide_id"]).issubset(train_sids)
    assert len(set(hnm_s1_df["slide_id"]) & val_sids) == 0
    assert (hnm_s1_df["annotation_status"] != "partial").all()
if len(hnm_s2_df) > 0:
    assert set(hnm_s2_df["slide_id"]).issubset(train_sids)
    assert len(set(hnm_s2_df["slide_id"]) & val_sids) == 0
    assert (hnm_s2_df["annotation_status"] != "partial").all()

hnm_s1_df.to_csv(WORKING_DIR / "hnm_stage1_manifest.csv", index=False)
hnm_s2_df.to_csv(WORKING_DIR / "hnm_stage2_manifest.csv", index=False)

s1_tr_hnm_df = pd.concat(
    [s1_tr_df, hnm_s1_df[hnm_s1_df["slide_id"].isin(internal_train_sids)]],
    ignore_index=True,
)
s1_iv_hnm_df = pd.concat(
    [s1_iv_df, hnm_s1_df[hnm_s1_df["slide_id"].isin(internal_val_sids)]],
    ignore_index=True,
)
s2_tr_hnm_df = pd.concat(
    [s2_tr_df, hnm_s2_df[hnm_s2_df["slide_id"].isin(internal_train_sids)]],
    ignore_index=True,
)
s2_iv_hnm_df = pd.concat(
    [s2_iv_df, hnm_s2_df[hnm_s2_df["slide_id"].isin(internal_val_sids)]],
    ignore_index=True,
)

assert len(set(s1_tr_hnm_df["slide_id"]) & set(s1_iv_hnm_df["slide_id"])) == 0
assert len(set(s2_tr_hnm_df["slide_id"]) & set(s2_iv_hnm_df["slide_id"])) == 0
print(
    f"[HNM Complete] Elapsed={time.time()-t_hnm:.1f}s | "
    f"S1 tr/iv={len(s1_tr_hnm_df)}/{len(s1_iv_hnm_df)} (+{len(hnm_s1_df)} HNM) | "
    f"S2 tr/iv={len(s2_tr_hnm_df)}/{len(s2_iv_hnm_df)} (+{len(hnm_s2_df)} HNM)"
)

# -----------------------------------------------------------------------------
# Round 2: Fine-Tune Stage-1A & Train Diverse Stage-1B on HNM-Enriched Dataset
# -----------------------------------------------------------------------------
S1A_BEST_PATH = WORKING_DIR / "stage1a_r2_best.pt"
train_stage1_model(
    model=stage1a_model,
    tr_df=s1_tr_hnm_df,
    iv_df=s1_iv_hnm_df,
    mean=S1A_MEAN,
    std=S1A_STD,
    ckpt_path=S1A_BEST_PATH,
    tag="Stage-1A-R2",
    epochs=STAGE1_R2_EPOCHS,
    backbone_lr=6.0e-5,
    head_lr=2.5e-4,
    warmup_epochs=1,
    patience=3,
    min_epochs=3,
)

S1B_BEST_PATH = WORKING_DIR / "stage1b_best.pt"
train_stage1_model(
    model=stage1b_model,
    tr_df=s1_tr_hnm_df,
    iv_df=s1_iv_hnm_df,
    mean=S1B_MEAN,
    std=S1B_STD,
    ckpt_path=S1B_BEST_PATH,
    tag="Stage-1B",
    epochs=STAGE1B_EPOCHS,
    backbone_lr=1.6e-4,
    head_lr=6.0e-4,
    warmup_epochs=1,
    patience=3,
    min_epochs=4,
)

# -----------------------------------------------------------------------------
# Train Dual-Scale Stage-2A & Stage-2B Ensemble on HNM-Enriched Dataset
# -----------------------------------------------------------------------------
S2A_BEST_PATH = WORKING_DIR / "stage2a_best.pt"
train_stage2_model(
    model=stage2a_model,
    tr_df=s2_tr_hnm_df,
    iv_df=s2_iv_hnm_df,
    mean=S2A_MEAN,
    std=S2A_STD,
    ctx_mean=CTX_MEAN,
    ctx_std=CTX_STD,
    ckpt_path=S2A_BEST_PATH,
    tag="Stage-2A",
    epochs=STAGE2_EPOCHS,
    backbone_lr=1.3e-4,
    head_lr=5.0e-4,
    warmup_epochs=1,
    patience=3,
    min_epochs=4,
)

S2B_BEST_PATH = WORKING_DIR / "stage2b_best.pt"
train_stage2_model(
    model=stage2b_model,
    tr_df=s2_tr_hnm_df,
    iv_df=s2_iv_hnm_df,
    mean=S2B_MEAN,
    std=S2B_STD,
    ctx_mean=CTX_MEAN,
    ctx_std=CTX_STD,
    ckpt_path=S2B_BEST_PATH,
    tag="Stage-2B",
    epochs=STAGE2_EPOCHS,
    backbone_lr=1.0e-4,
    head_lr=4.5e-4,
    warmup_epochs=1,
    patience=3,
    min_epochs=4,
)

stage1a_model.eval()
stage1b_model.eval()
stage2a_model.eval()
stage2b_model.eval()

# =============================================================================
# 7. Unified Multi-Backbone Dual-Scale Inference Engine (Identical Val & Test)
# =============================================================================
MAP_DS = 16.0
TILE_MAP_DS = 64.0
S1_INFER_CHUNK = 128
S1_GPU_BS = 48
S2_GPU_BS = 48
PROB_CAND_THRESH = 0.025
MAX_CANDIDATES_PER_SLIDE = 90
S1B_GATE_SEG_THRESH = 0.020
S1B_GATE_TILE_THRESH = 0.030
INFER_WORKERS = 12


@torch.no_grad()
def _run_stage1_gpu_chunk(rgb_list, tab_list):
    """Run fast gated dual-backbone (Stage-1A all tiles + Stage-1B on triggered tiles) on 10x tiles."""
    n = len(rgb_list)
    u8 = np.stack(rgb_list, axis=0)
    tab_arr = np.stack(tab_list, axis=0).astype(np.float32)

    seg_probs_out = np.empty((n, STAGE1_MASK_SIZE, STAGE1_MASK_SIZE), dtype=np.float32)
    tile_probs_out = np.empty((n,), dtype=np.float32)

    with _GPU_LOCK:
        stage1a_model.eval()
        stage1b_model.eval()
        for start in range(0, n, S1_GPU_BS):
            end = min(n, start + S1_GPU_BS)
            x01 = (
                torch.from_numpy(u8[start:end])
                .to(DEVICE, non_blocking=True)
                .permute(0, 3, 1, 2)
                .float()
                .mul_(1.0 / 255.0)
            )
            xa = (x01 - S1A_MEAN_T) / S1A_STD_T
            tb = torch.from_numpy(tab_arr[start:end]).to(DEVICE, non_blocking=True)

            with torch.amp.autocast(AMP_DEVICE_TYPE, dtype=AMP_DTYPE, enabled=USE_CUDA):
                out_a = stage1a_model(xa, tb)
                sp_a = torch.sigmoid(out_a["seg_logits"].squeeze(1).float())
                tp_a = torch.sigmoid(out_a["tile_logit"].squeeze(1).float())

                sp_a_max = sp_a.flatten(1).max(dim=1).values
                trig_mask = (sp_a_max >= S1B_GATE_SEG_THRESH) | (
                    tp_a >= S1B_GATE_TILE_THRESH
                )

                if trig_mask.any():
                    trig_idx = torch.nonzero(trig_mask, as_tuple=False).squeeze(1)
                    xb = (x01[trig_idx] - S1B_MEAN_T) / S1B_STD_T
                    out_b = stage1b_model(xb, tb[trig_idx])
                    sp_b = torch.sigmoid(out_b["seg_logits"].squeeze(1).float())
                    tp_b = torch.sigmoid(out_b["tile_logit"].squeeze(1).float())
                    sp = sp_a.clone()
                    tp = tp_a.clone()
                    sp[trig_idx] = 0.5 * (sp_a[trig_idx] + sp_b)
                    tp[trig_idx] = 0.5 * (tp_a[trig_idx] + tp_b)
                else:
                    sp = sp_a
                    tp = tp_a

            seg_probs_out[start:end] = sp.cpu().numpy()
            tile_probs_out[start:end] = tp.cpu().numpy()

    return seg_probs_out, tile_probs_out


@torch.no_grad()
def _run_stage1_centered_tta_batch(rgb_list, tab_list):
    """
    Re-evaluate centered 512x512 Level-3 candidate tiles with 4-view D4 TTA
    through both Stage-1A and Stage-1B to eliminate stride-512 border truncation.
    """
    n = len(rgb_list)
    if n == 0:
        z = np.zeros((0,), dtype=np.float32)
        return z, z, z, z, np.zeros((0, 2), dtype=np.float32)

    u8 = np.stack(rgb_list, axis=0)
    tab_arr = np.stack(tab_list, axis=0).astype(np.float32)

    s1a_peak_out = np.empty((n,), dtype=np.float32)
    s1b_peak_out = np.empty((n,), dtype=np.float32)
    s1_peak_out = np.empty((n,), dtype=np.float32)
    s1_tile_out = np.empty((n,), dtype=np.float32)
    shift_out = np.zeros((n, 2), dtype=np.float32)

    c0 = STAGE1_MASK_SIZE // 2 - 16
    c1 = STAGE1_MASK_SIZE // 2 + 16

    with _GPU_LOCK:
        stage1a_model.eval()
        stage1b_model.eval()
        for start in range(0, n, 16):
            end = min(n, start + 16)
            x01 = (
                torch.from_numpy(u8[start:end])
                .to(DEVICE, non_blocking=True)
                .permute(0, 3, 1, 2)
                .float()
                .mul_(1.0 / 255.0)
            )
            xa = (x01 - S1A_MEAN_T) / S1A_STD_T
            xb = (x01 - S1B_MEAN_T) / S1B_STD_T
            tb = torch.from_numpy(tab_arr[start:end]).to(DEVICE, non_blocking=True)

            with torch.amp.autocast(AMP_DEVICE_TYPE, dtype=AMP_DTYPE, enabled=USE_CUDA):
                sp_a_acc = None
                sp_b_acc = None
                tp_acc = None
                for v_idx in range(4):
                    if v_idx == 0:
                        xa_v, xb_v = xa, xb
                    elif v_idx == 1:
                        xa_v, xb_v = torch.flip(xa, dims=[3]), torch.flip(xb, dims=[3])
                    elif v_idx == 2:
                        xa_v, xb_v = torch.flip(xa, dims=[2]), torch.flip(xb, dims=[2])
                    else:
                        xa_v = torch.rot90(xa, 1, dims=[2, 3])
                        xb_v = torch.rot90(xb, 1, dims=[2, 3])

                    oa = stage1a_model(xa_v, tb)
                    ob = stage1b_model(xb_v, tb)

                    pa = torch.sigmoid(oa["seg_logits"].squeeze(1).float())
                    pb = torch.sigmoid(ob["seg_logits"].squeeze(1).float())
                    ta = torch.sigmoid(oa["tile_logit"].squeeze(1).float())
                    tb_p = torch.sigmoid(ob["tile_logit"].squeeze(1).float())

                    if v_idx == 1:
                        pa = torch.flip(pa, dims=[2])
                        pb = torch.flip(pb, dims=[2])
                    elif v_idx == 2:
                        pa = torch.flip(pa, dims=[1])
                        pb = torch.flip(pb, dims=[1])
                    elif v_idx == 3:
                        pa = torch.rot90(pa, 3, dims=[1, 2])
                        pb = torch.rot90(pb, 3, dims=[1, 2])

                    sp_a_acc = pa if sp_a_acc is None else (sp_a_acc + pa)
                    sp_b_acc = pb if sp_b_acc is None else (sp_b_acc + pb)
                    tp_v = 0.5 * (ta + tb_p)
                    tp_acc = tp_v if tp_acc is None else (tp_acc + tp_v)

                sp_a_m = (sp_a_acc * 0.25)[:, c0:c1, c0:c1]
                sp_b_m = (sp_b_acc * 0.25)[:, c0:c1, c0:c1]
                sp_ens_m = 0.5 * (sp_a_m + sp_b_m)
                tp_m = tp_acc * 0.25

                flat_ens = sp_ens_m.reshape(end - start, -1)
                ens_max, ens_idx = flat_ens.max(dim=1)
                a_max = sp_a_m.reshape(end - start, -1).max(dim=1).values
                b_max = sp_b_m.reshape(end - start, -1).max(dim=1).values

            s1a_peak_out[start:end] = a_max.cpu().numpy()
            s1b_peak_out[start:end] = b_max.cpu().numpy()
            s1_peak_out[start:end] = ens_max.cpu().numpy()
            s1_tile_out[start:end] = tp_m.cpu().numpy()

            w_sub = c1 - c0
            idx_np = ens_idx.cpu().numpy()
            dy_np = (idx_np // w_sub) - (w_sub * 0.5)
            dx_np = (idx_np % w_sub) - (w_sub * 0.5)
            shift_out[start:end, 0] = dx_np
            shift_out[start:end, 1] = dy_np

    return s1_peak_out, s1a_peak_out, s1b_peak_out, s1_tile_out, shift_out


@torch.no_grad()
def _run_stage2_dual_gpu_batch(rgb_list, ctx_list, tab_list):
    """
    Run Dual-Scale Stage-2A + Stage-2B ensemble on paired (20x, 5x) patches
    with synchronized 4-view D4 TTA.
    """
    n = len(rgb_list)
    if n == 0:
        z = np.zeros((0,), dtype=np.float32)
        return z, z, z

    u8_20 = np.stack(rgb_list, axis=0)
    u8_05 = np.stack(ctx_list, axis=0)
    tab_arr = np.stack(tab_list, axis=0).astype(np.float32)

    p_ens_out = np.empty((n,), dtype=np.float32)
    p_a_out = np.empty((n,), dtype=np.float32)
    p_b_out = np.empty((n,), dtype=np.float32)

    with _GPU_LOCK:
        stage2a_model.eval()
        stage2b_model.eval()
        for start in range(0, n, S2_GPU_BS):
            end = min(n, start + S2_GPU_BS)
            x01 = (
                torch.from_numpy(u8_20[start:end])
                .to(DEVICE, non_blocking=True)
                .permute(0, 3, 1, 2)
                .float()
                .mul_(1.0 / 255.0)
            )
            c01 = (
                torch.from_numpy(u8_05[start:end])
                .to(DEVICE, non_blocking=True)
                .permute(0, 3, 1, 2)
                .float()
                .mul_(1.0 / 255.0)
            )
            xa = (x01 - S2A_MEAN_T) / S2A_STD_T
            xb = (x01 - S2B_MEAN_T) / S2B_STD_T
            xc = (c01 - CTX_MEAN_T) / CTX_STD_T
            tb = torch.from_numpy(tab_arr[start:end]).to(DEVICE, non_blocking=True)

            with torch.amp.autocast(AMP_DEVICE_TYPE, dtype=AMP_DTYPE, enabled=USE_CUDA):
                pa_acc = None
                pb_acc = None
                for v_idx in range(4):
                    if v_idx == 0:
                        xa_v, xb_v, xc_v = xa, xb, xc
                    elif v_idx == 1:
                        xa_v = torch.flip(xa, dims=[3])
                        xb_v = torch.flip(xb, dims=[3])
                        xc_v = torch.flip(xc, dims=[3])
                    elif v_idx == 2:
                        xa_v = torch.flip(xa, dims=[2])
                        xb_v = torch.flip(xb, dims=[2])
                        xc_v = torch.flip(xc, dims=[2])
                    else:
                        xa_v = torch.rot90(xa, 1, dims=[2, 3])
                        xb_v = torch.rot90(xb, 1, dims=[2, 3])
                        xc_v = torch.rot90(xc, 1, dims=[2, 3])

                    pa_v = torch.sigmoid(
                        stage2a_model(xa_v, xc_v, tb)["logit"].squeeze(1).float()
                    )
                    pb_v = torch.sigmoid(
                        stage2b_model(xb_v, xc_v, tb)["logit"].squeeze(1).float()
                    )
                    pa_acc = pa_v if pa_acc is None else (pa_acc + pa_v)
                    pb_acc = pb_v if pb_acc is None else (pb_acc + pb_v)

                pa_m = pa_acc * 0.25
                pb_m = pb_acc * 0.25
                pe_m = 0.5 * (pa_m + pb_m)

            p_a_out[start:end] = pa_m.cpu().numpy()
            p_b_out[start:end] = pb_m.cpu().numpy()
            p_ens_out[start:end] = pe_m.cpu().numpy()

    return p_ens_out, p_a_out, p_b_out


def _compute_component_solidity(sub_lbl_u8):
    """Compute convex-hull solidity of a connected component (downsampled if huge)."""
    bh, bw = sub_lbl_u8.shape
    area = float(sub_lbl_u8.sum())
    if area < 4.0:
        return 1.0
    if max(bh, bw) > 512:
        sc = 512.0 / float(max(bh, bw))
        sub_small = cv2.resize(
            sub_lbl_u8,
            (max(2, int(round(bw * sc))), max(2, int(round(bh * sc)))),
            interpolation=cv2.INTER_NEAREST,
        )
        area_s = float(sub_small.sum())
    else:
        sub_small = sub_lbl_u8
        area_s = area
    contours, _ = cv2.findContours(
        sub_small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return 1.0
    pts = np.vstack(contours)
    hull = cv2.convexHull(pts)
    hull_area = float(cv2.contourArea(hull))
    if hull_area <= 1.0:
        return 1.0
    return float(np.clip(area_s / hull_area, 0.0, 1.0))


def _extract_candidates_from_heatmap(
    prob_map, tile_prob_map, tissue_mask_thumb, level0_w, level0_h, mpp_x
):
    """
    Extract candidate lesion peaks via direct 2D local-maxima NMS (150um physical
    separation) on the native MAP_DS=8.0 heatmap, compute morphological features
    on sharper local components (>=max(0.12, 0.35*peak)), and generate 3 verification
    points (peak + +-35um offsets for small focal candidates).
    """
    map_h, map_w = prob_map.shape
    tmap_h, tmap_w = tile_prob_map.shape
    is_u16 = prob_map.dtype == np.uint16
    raw_thr = int(PROB_CAND_THRESH * 65535.0) if is_u16 else PROB_CAND_THRESH
    if int(prob_map.max()) < raw_thr if is_u16 else float(prob_map.max()) < raw_thr:
        return []

    # Crop to active ROI to accelerate 2D filtering and bound RAM on MAP_DS=8.0 maps
    active_thr = int(PROB_CAND_THRESH * 0.6 * 65535.0) if is_u16 else (PROB_CAND_THRESH * 0.6)
    act_rows = np.flatnonzero((prob_map >= active_thr).any(axis=1))
    if len(act_rows) == 0:
        return []
    act_cols = np.flatnonzero((prob_map[act_rows[0] : act_rows[-1] + 1] >= active_thr).any(axis=0))
    if len(act_cols) == 0:
        return []

    pad_roi = 64
    ry0 = max(0, int(act_rows[0]) - pad_roi)
    ry1 = min(map_h, int(act_rows[-1]) + 1 + pad_roi)
    rx0 = max(0, int(act_cols[0]) - pad_roi)
    rx1 = min(map_w, int(act_cols[-1]) + 1 + pad_roi)

    if is_u16:
        pm_roi = prob_map[ry0:ry1, rx0:rx1].astype(np.float32) * (1.0 / 65535.0)
    else:
        pm_roi = prob_map[ry0:ry1, rx0:rx1].astype(np.float32, copy=True)

    # Apply recall-safe dilated tissue mask onto the cropped ROI
    th_t, tw_t = tissue_mask_thumb.shape[:2]
    tx0_t = max(0, int(math.floor((rx0 / float(map_w)) * tw_t)) - 2)
    ty0_t = max(0, int(math.floor((ry0 / float(map_h)) * th_t)) - 2)
    tx1_t = min(tw_t, int(math.ceil((rx1 / float(map_w)) * tw_t)) + 2)
    ty1_t = min(th_t, int(math.ceil((ry1 / float(map_h)) * th_t)) + 2)
    tmask_sub = tissue_mask_thumb[ty0_t:ty1_t, tx0_t:tx1_t].astype(np.uint8)
    k_dil_t = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    tmask_sub = cv2.dilate(tmask_sub, k_dil_t, iterations=1)
    tmask_roi = cv2.resize(
        tmask_sub, (rx1 - rx0, ry1 - ry0), interpolation=cv2.INTER_NEAREST
    )
    pm_roi *= tmask_roi.astype(np.float32)
    if float(pm_roi.max()) < PROB_CAND_THRESH:
        return []

    pm_smooth = cv2.GaussianBlur(pm_roi, (0, 0), sigmaX=1.2, sigmaY=1.2)
    um_per_px = MAP_DS * float(mpp_x)
    roi_h, roi_w = pm_smooth.shape

    # Gentle plateau tie-breaker so saturated macrometastasis cores peak at their center
    pm_tie = pm_smooth + 1e-4 * cv2.GaussianBlur(pm_smooth, (0, 0), sigmaX=5.0, sigmaY=5.0)

    local_win_px = max(9, int(round(75.0 / max(um_per_px, 0.5))) | 1)
    global_nms_px = max(20, int(round(150.0 / max(um_per_px, 0.5))))
    local_max = ndimage.maximum_filter(pm_tie, size=local_win_px)
    peak_mask = (pm_tie == local_max) & (pm_smooth >= PROB_CAND_THRESH)
    py_arr, px_arr = np.where(peak_mask)
    if len(py_arr) == 0:
        return []

    peak_vals = pm_smooth[py_arr, px_arr]
    order = np.argsort(peak_vals)[::-1]
    if len(order) > 4000:
        order = order[:4000]

    # Greedy 150um physical-separation NMS
    kept_peaks = []
    for oi in order:
        px = int(px_arr[oi])
        py = int(py_arr[oi])
        pv = float(peak_vals[oi])
        if any(math.hypot(px - kx, py - ky) < global_nms_px for kx, ky, _ in kept_peaks):
            continue
        kept_peaks.append((px, py, pv))
        if len(kept_peaks) >= MAX_CANDIDATES_PER_SLIDE:
            break

    scale_tmap_x = float(tmap_w) / float(map_w)
    scale_tmap_y = float(tmap_h) / float(map_h)
    local_rad = min(512, max(128, int(round(1000.0 / max(um_per_px, 0.5)))))
    off_35_px = max(4, int(round(35.0 / max(um_per_px, 0.5))))
    p90_rad = max(3, int(round(10.0 / max(um_per_px, 0.5))))

    kept = []
    for px, py, peak_val in kept_peaks:
        # Compute morphological features on sharper local component (>=max(0.12, 0.35*peak))
        lx0 = max(0, px - local_rad)
        ly0 = max(0, py - local_rad)
        lx1 = min(roi_w, px + local_rad + 1)
        ly1 = min(roi_h, py + local_rad + 1)
        loc_pm = pm_smooth[ly0:ly1, lx0:lx1]
        c_px = px - lx0
        c_py = py - ly0

        if peak_val >= 0.14:
            sharp_thr = max(0.12, 0.35 * peak_val)
        else:
            sharp_thr = max(PROB_CAND_THRESH * 0.85, 0.50 * peak_val)

        loc_bin = (loc_pm >= sharp_thr).astype(np.uint8)
        loc_bin[c_py, c_px] = 1
        _, loc_lbls = cv2.connectedComponents(loc_bin, connectivity=8)
        tgt_lbl = int(loc_lbls[c_py, c_px])
        comp_mask = loc_lbls == tgt_lbl

        vals = loc_pm[comp_mask]
        area_px = int(comp_mask.sum())
        area_um2 = float(area_px) * (um_per_px**2)
        eq_diam_um = 2.0 * math.sqrt(max(area_um2, 1.0) / math.pi)
        comp_mass = float(vals.sum()) * (um_per_px**2) / 1000.0
        comp_mean = float(vals.mean()) if len(vals) > 0 else peak_val
        comp_solidity = _compute_component_solidity(comp_mask.astype(np.uint8))

        gx = rx0 + px
        gy = ry0 + py

        # Multi-point Stage-2 verification: spaced interior points for larger lesions,
        # plus symmetric +-35um spatial offsets for small focal candidates
        verify_pts = [(gx, gy)]
        if eq_diam_um >= 120.0 and area_px >= 160:
            ys_c, xs_c = np.where(comp_mask & (loc_pm >= 0.65 * peak_val))
            if len(ys_c) >= 3:
                if len(ys_c) > 4000:
                    step_s = max(1, len(ys_c) // 4000)
                    ys_c, xs_c = ys_c[::step_s], xs_c[::step_s]
                order_v = np.argsort(loc_pm[ys_c, xs_c])[::-1]
                min_v_dist = max(float(off_35_px), min(64.0, math.sqrt(area_px) * 0.35))
                for vi in order_v:
                    vx = rx0 + lx0 + int(xs_c[vi])
                    vy = ry0 + ly0 + int(ys_c[vi])
                    if all(
                        math.hypot(vx - ax, vy - ay) >= min_v_dist
                        for ax, ay in verify_pts
                    ):
                        verify_pts.append((vx, vy))
                        if len(verify_pts) >= 3:
                            break

        if len(verify_pts) < 3:
            # Choose axis with strongest local probability response for +-35um offsets
            diag_off = max(3, int(round(off_35_px * 0.7071)))
            axis_pairs = [
                ((off_35_px, 0), (-off_35_px, 0)),
                ((0, off_35_px), (0, -off_35_px)),
                ((diag_off, diag_off), (-diag_off, -diag_off)),
                ((diag_off, -diag_off), (-diag_off, diag_off)),
            ]
            best_pair = axis_pairs[0]
            best_pair_score = -1.0
            for (dx1, dy1), (dx2, dy2) in axis_pairs:
                x1r = int(np.clip(px + dx1, 0, roi_w - 1))
                y1r = int(np.clip(py + dy1, 0, roi_h - 1))
                x2r = int(np.clip(px + dx2, 0, roi_w - 1))
                y2r = int(np.clip(py + dy2, 0, roi_h - 1))
                sc_pair = float(pm_smooth[y1r, x1r]) + float(pm_smooth[y2r, x2r])
                if sc_pair > best_pair_score:
                    best_pair_score = sc_pair
                    best_pair = ((dx1, dy1), (dx2, dy2))
            for dx_o, dy_o in best_pair:
                if len(verify_pts) >= 3:
                    break
                vx = int(np.clip(gx + dx_o, 0, map_w - 1))
                vy = int(np.clip(gy + dy_o, 0, map_h - 1))
                if all(math.hypot(vx - ax, vy - ay) >= 2.0 for ax, ay in verify_pts):
                    verify_pts.append((vx, vy))

        wy0, wy1 = max(0, py - p90_rad), min(roi_h, py + p90_rad + 1)
        wx0, wx1 = max(0, px - p90_rad), min(roi_w, px + p90_rad + 1)
        s1_p90 = float(np.percentile(pm_smooth[wy0:wy1, wx0:wx1], 90))
        tmy = int(np.clip(int(gy * scale_tmap_y), 0, tmap_h - 1))
        tmx = int(np.clip(int(gx * scale_tmap_x), 0, tmap_w - 1))
        s1_tile = float(tile_prob_map[tmy, tmx])

        kept.append(
            {
                "mx": gx,
                "my": gy,
                "s1_peak": peak_val,
                "s1_p90": s1_p90,
                "s1_tile": s1_tile,
                "comp_diam_um": eq_diam_um,
                "comp_area_um2": area_um2,
                "comp_mass": comp_mass,
                "comp_mean": comp_mean,
                "comp_solidity": comp_solidity,
                "verify_pts": verify_pts,
            }
        )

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
    Complete leak-free multi-backbone 3-magnification (10x + 20x + 5x) inference:
      1. Fast gated Stage-1A + Stage-1B scan at Level-2 (10x) onto native MAP_DS=8.0 heatmap
      2. Centered 512x512 Level-2 4-view D4 TTA re-evaluation of both Stage-1 models
      3. Multi-point (peak + +-35um/spaced offsets) 4-view D4 TTA verification through
         dual-scale Stage-2A (20x+5x) and Stage-2B (20x+5x)
    Identical across internal_val, validation, and test slides.
    """
    meta = slide_meta_map[sid]
    lvls = slide_levels_map[sid]
    level0_w = int(meta["level0_w"])
    level0_h = int(meta["level0_h"])
    mpp_x = float(meta["mpp_x"])

    s1_info = lvls[int(meta["stage1_lvl"])]
    ctx_info = lvls[int(meta["ctx_lvl"])]
    s2_info = lvls[int(meta["stage2_lvl"])]
    s1_lvl = int(s1_info["level_idx"])
    s1_sx, s1_sy = float(s1_info["downsample_x"]), float(s1_info["downsample_y"])
    s1_tw, s1_th = max(1, int(s1_info["tile_w"])), max(1, int(s1_info["tile_h"]))

    ctx_lvl = int(ctx_info["level_idx"])
    ctx_sx, ctx_sy = float(ctx_info["downsample_x"]), float(ctx_info["downsample_y"])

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
    tmap_w = max(1, int(math.ceil(level0_w / TILE_MAP_DS)))
    tmap_h = max(1, int(math.ceil(level0_h / TILE_MAP_DS)))
    prob_map = np.zeros((map_h, map_w), dtype=np.uint16)
    tile_prob_map = np.zeros((tmap_h, tmap_w), dtype=np.float32)

    tile_coords = list(
        zip(
            tiles_sorted["x_lvl"].astype(int).tolist(),
            tiles_sorted["y_lvl"].astype(int).tolist(),
        )
    )

    with RemoteWSIReader(
        meta["image_uri"], file_size=int(meta["image_size_bytes"]), tile_cache_size=384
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
                sp_res = (
                    sp
                    if (sp.shape[1] == tw_m and sp.shape[0] == th_m)
                    else cv2.resize(sp, (tw_m, th_m), interpolation=cv2.INTER_LINEAR)
                )

                cx0_m = max(0, mx0)
                cy0_m = max(0, my0)
                cx1_m = min(map_w, mx0 + tw_m)
                cy1_m = min(map_h, my0 + th_m)
                if cx1_m > cx0_m and cy1_m > cy0_m:
                    sx0_m, sy0_m = cx0_m - mx0, cy0_m - my0
                    sx1_m, sy1_m = sx0_m + (cx1_m - cx0_m), sy0_m + (cy1_m - cy0_m)
                    sp_u16 = np.clip(
                        sp_res[sy0_m:sy1_m, sx0_m:sx1_m] * 65535.0, 0.0, 65535.0
                    ).astype(np.uint16)
                    prob_map[cy0_m:cy1_m, cx0_m:cx1_m] = np.maximum(
                        prob_map[cy0_m:cy1_m, cx0_m:cx1_m],
                        sp_u16,
                    )

                tx0_m = max(0, int(round((xl * s1_sx) / TILE_MAP_DS)))
                ty0_m = max(0, int(round((yl * s1_sy) / TILE_MAP_DS)))
                tx1_m = min(
                    tmap_w, int(round(((xl + STAGE1_TILE_SIZE) * s1_sx) / TILE_MAP_DS))
                )
                ty1_m = min(
                    tmap_h, int(round(((yl + STAGE1_TILE_SIZE) * s1_sy) / TILE_MAP_DS))
                )
                if tx1_m > tx0_m and ty1_m > ty0_m:
                    tile_prob_map[ty0_m:ty1_m, tx0_m:tx1_m] = np.maximum(
                        tile_prob_map[ty0_m:ty1_m, tx0_m:tx1_m], float(tp)
                    )

        candidates = _extract_candidates_from_heatmap(
            prob_map, tile_prob_map, tmask_thumb, level0_w, level0_h, mpp_x
        )
        del prob_map, tile_prob_map

        if len(candidates) > 0:
            # 1) Centered 512x512 Level-2 (10x) 4-view D4 TTA re-evaluation of both S1A & S1B
            center_regions = []
            for cand in candidates:
                xl_c = int(round(cand["x0"] / s1_sx - STAGE1_TILE_SIZE * 0.5))
                yl_c = int(round(cand["y0"] / s1_sy - STAGE1_TILE_SIZE * 0.5))
                center_regions.append(
                    (xl_c, yl_c, STAGE1_TILE_SIZE, STAGE1_TILE_SIZE)
                )
            reader.prefetch_regions(s1_lvl, center_regions)

            ctr_rgbs = []
            ctr_tabs = []
            ctr_bds = []
            for cand, (xl_c, yl_c, _, _) in zip(candidates, center_regions):
                rgb_c = reader.read_region_level(
                    s1_lvl, xl_c, yl_c, STAGE1_TILE_SIZE, STAGE1_TILE_SIZE
                )
                bd_c = _lookup_border_dist(
                    bdist_thumb, cand["x0"], cand["y0"], level0_w, level0_h
                )
                feats_c = compute_patch_stain_features(
                    rgb_c, stain_decomposer, border_dist_val=bd_c
                )
                ctr_rgbs.append(rgb_c)
                ctr_tabs.append(_zscore_features(feats_c, "stage1"))
                ctr_bds.append(bd_c)

            (
                s1_ctr_peak,
                s1a_ctr_peak,
                s1b_ctr_peak,
                s1_ctr_tile,
                ctr_shifts,
            ) = _run_stage1_centered_tta_batch(ctr_rgbs, ctr_tabs)

            # Apply bounded sub-tile coordinate refinement from centered TTA peak
            mask_step_l0_x = (STAGE1_TILE_SIZE * s1_sx) / float(STAGE1_MASK_SIZE)
            mask_step_l0_y = (STAGE1_TILE_SIZE * s1_sy) / float(STAGE1_MASK_SIZE)
            for c_idx, cand in enumerate(candidates):
                dx_m = float(np.clip(ctr_shifts[c_idx, 0], -12.0, 12.0))
                dy_m = float(np.clip(ctr_shifts[c_idx, 1], -12.0, 12.0))
                old_x0 = int(cand["x0"])
                old_y0 = int(cand["y0"])
                rx0 = int(
                    np.clip(
                        round(old_x0 + dx_m * mask_step_l0_x), 0, level0_w - 1
                    )
                )
                ry0 = int(
                    np.clip(
                        round(old_y0 + dy_m * mask_step_l0_y), 0, level0_h - 1
                    )
                )
                shift_x = rx0 - old_x0
                shift_y = ry0 - old_y0
                cand["x0"] = rx0
                cand["y0"] = ry0
                cand["verify_pts_l0"] = [
                    (
                        int(np.clip(vx + shift_x, 0, level0_w - 1)),
                        int(np.clip(vy + shift_y, 0, level0_h - 1)),
                    )
                    for (vx, vy) in cand["verify_pts_l0"]
                ]

            # 2) Dual-Scale (20x + 5x) multi-point 4-view D4 TTA verification
            patch_jobs = []
            for c_idx, cand in enumerate(candidates):
                pts_use = (
                    cand["verify_pts_l0"][:3]
                    if c_idx < 45
                    else cand["verify_pts_l0"][:1]
                )
                for p_i, (px0, py0) in enumerate(pts_use):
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
                    x_ctx = int(round(px0 / ctx_sx - STAGE2_PATCH_SIZE * 0.5))
                    y_ctx = int(round(py0 / ctx_sy - STAGE2_PATCH_SIZE * 0.5))
                    patch_jobs.append((c_idx, p_i, x2, y2, px0, py0, x_ctx, y_ctx))

            patch_jobs.sort(key=lambda j: (j[3] // s2_th, j[2] // s2_tw))
            reader.prefetch_regions(
                ctx_lvl,
                [
                    (j[6], j[7], STAGE2_PATCH_SIZE, STAGE2_PATCH_SIZE)
                    for j in patch_jobs
                ],
            )
            reader.prefetch_regions(
                s2_lvl,
                [
                    (j[2], j[3], STAGE2_PATCH_SIZE, STAGE2_PATCH_SIZE)
                    for j in patch_jobs
                ],
            )

            s2_rgbs = []
            s2_ctxs = []
            s2_tabs = []
            for c_idx, p_i, x2, y2, px0, py0, x_ctx, y_ctx in patch_jobs:
                rgb2 = reader.read_region_level(
                    s2_lvl, x2, y2, STAGE2_PATCH_SIZE, STAGE2_PATCH_SIZE
                )
                ctx5 = reader.read_region_level(
                    ctx_lvl, x_ctx, y_ctx, STAGE2_PATCH_SIZE, STAGE2_PATCH_SIZE
                )
                bd = _lookup_border_dist(bdist_thumb, px0, py0, level0_w, level0_h)
                feats2 = compute_patch_stain_features(
                    rgb2, stain_decomposer, border_dist_val=bd
                )
                s2_rgbs.append(rgb2)
                s2_ctxs.append(ctx5)
                s2_tabs.append(_zscore_features(feats2, "stage2"))

            s2_ens_p, s2a_p, s2b_p = _run_stage2_dual_gpu_batch(
                s2_rgbs, s2_ctxs, s2_tabs
            )

            per_cand_ens = [[] for _ in range(len(candidates))]
            per_cand_a = [[] for _ in range(len(candidates))]
            per_cand_b = [[] for _ in range(len(candidates))]
            for (c_idx, _, _, _, _, _, _, _), pe, pa, pb in zip(
                patch_jobs, s2_ens_p, s2a_p, s2b_p
            ):
                per_cand_ens[c_idx].append(float(pe))
                per_cand_a[c_idx].append(float(pa))
                per_cand_b[c_idx].append(float(pb))

            clean_candidates = []
            for c_idx, cand in enumerate(candidates):
                sc_e = per_cand_ens[c_idx]
                sc_a = per_cand_a[c_idx]
                sc_b = per_cand_b[c_idx]
                s2_max = float(max(sc_e)) if sc_e else 0.0
                s2_mean = float(np.mean(sc_e)) if sc_e else 0.0
                s2_agg = 0.65 * s2_max + 0.35 * s2_mean
                s2a_agg = (
                    0.65 * float(max(sc_a)) + 0.35 * float(np.mean(sc_a))
                    if sc_a
                    else 0.0
                )
                s2b_agg = (
                    0.65 * float(max(sc_b)) + 0.35 * float(np.mean(sc_b))
                    if sc_b
                    else 0.0
                )
                clean_candidates.append(
                    {
                        "x0": int(cand["x0"]),
                        "y0": int(cand["y0"]),
                        "s1_peak": round(float(cand["s1_peak"]), 5),
                        "s1_p90": round(float(cand["s1_p90"]), 5),
                        "s1_tile": round(float(cand["s1_tile"]), 5),
                        "s1_center_peak": round(float(s1_ctr_peak[c_idx]), 5),
                        "s1a_center": round(float(s1a_ctr_peak[c_idx]), 5),
                        "s1b_center": round(float(s1b_ctr_peak[c_idx]), 5),
                        "s1_center_tile": round(float(s1_ctr_tile[c_idx]), 5),
                        "s2_prob": round(s2_agg, 5),
                        "s2a_prob": round(s2a_agg, 5),
                        "s2b_prob": round(s2b_agg, 5),
                        "s2_max": round(s2_max, 5),
                        "comp_diam_um": round(float(cand["comp_diam_um"]), 1),
                        "comp_area_um2": round(float(cand["comp_area_um2"]), 1),
                        "comp_mass": round(float(cand["comp_mass"]), 3),
                        "comp_mean": round(float(cand["comp_mean"]), 5),
                        "comp_solidity": round(float(cand["comp_solidity"]), 4),
                        "border_dist": round(float(ctr_bds[c_idx]), 4),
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


CALIBRATOR_REGISTRY = {}


def build_candidate_feature_matrix(candidates):
    """
    Build candidate-level + slide-context feature matrix strictly from
    inference outputs (zero label/annotation leakage, identical for val & test).
    """
    if not candidates:
        return np.zeros((0, 19), dtype=np.float32)

    s1_ctrs = [float(c["s1_center_peak"]) for c in candidates]
    s2_ps = [float(c["s2_prob"]) for c in candidates]
    slide_max_s1 = max(s1_ctrs)
    slide_max_s2 = max(s2_ps)
    slide_n_strong = sum(
        1 for s1v, s2v in zip(s1_ctrs, s2_ps) if s1v >= 0.35 and s2v >= 0.35
    )
    slide_n_cands = len(candidates)

    rows = []
    for c in candidates:
        s1_pk = float(c["s1_peak"])
        s1_p90 = float(c["s1_p90"])
        s1_ctr = float(c["s1_center_peak"])
        s1a_c = float(c["s1a_center"])
        s1b_c = float(c["s1b_center"])
        s1_t = float(c["s1_center_tile"])
        s2_p = float(c["s2_prob"])
        s2a_p = float(c["s2a_prob"])
        s2b_p = float(c["s2b_prob"])
        s2_mx = float(c["s2_max"])

        rows.append(
            [
                _logit(s1_pk),
                _logit(s1_p90),
                _logit(s1_ctr),
                _logit(s1a_c),
                _logit(s1b_c),
                _logit(s1_t),
                _logit(s2_p),
                _logit(s2a_p),
                _logit(s2b_p),
                _logit(s2_mx),
                abs(_logit(s2a_p) - _logit(s2b_p)),
                math.log1p(max(0.0, float(c["comp_area_um2"]))),
                math.log1p(max(0.0, float(c["comp_diam_um"]))),
                math.log1p(max(0.0, float(c["comp_mass"]))),
                float(c["comp_solidity"]),
                float(c["border_dist"]),
                _logit(slide_max_s2),
                math.log1p(slide_n_strong),
                s2_p / (slide_max_s2 + 1e-4) + 0.5 * (s1_ctr / (slide_max_s1 + 1e-4))
                - 0.01 * math.log1p(slide_n_cands),
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def _label_internal_val_candidate(sid, x0, y0):
    """Ground-truth label for an internal_val_sids candidate using train_polygons ONLY."""
    assert sid in internal_val_sids, f"Refusing polygon lookup outside internal_val_sids: {sid}"
    if sid not in train_polygons:
        return 0
    t_polys = train_polygons[sid]["tumor"]
    e_polys = train_polygons[sid]["exclusion"]
    if _point_in_any_tumor(x0, y0, t_polys, e_polys):
        return 1
    mpp = float(slide_meta_map[sid]["mpp_x"])
    tol_px = 35.0 / max(mpp, 1e-4)
    for p in t_polys:
        if (
            x0 < p[:, 0].min() - tol_px
            or x0 > p[:, 0].max() + tol_px
            or y0 < p[:, 1].min() - tol_px
            or y0 > p[:, 1].max() + tol_px
        ):
            continue
        if cv2.pointPolygonTest(p.astype(np.float32), (float(x0), float(y0)), True) >= -tol_px:
            in_ex = False
            for ep in e_polys:
                if (
                    x0 >= ep[:, 0].min()
                    and x0 <= ep[:, 0].max()
                    and y0 >= ep[:, 1].min()
                    and y0 <= ep[:, 1].max()
                ):
                    if cv2.pointPolygonTest(ep.astype(np.float32), (float(x0), float(y0)), False) >= 0:
                        in_ex = True
                        break
            if not in_ex:
                return 1
    return 0


def fit_leak_free_calibrators(iv_candidates_map):
    """Fit L2-regularized LogisticRegression candidate calibrators strictly on internal_val_sids."""
    X_list = []
    y_list = []
    for sid, cands in iv_candidates_map.items():
        if not cands:
            continue
        X_s = build_candidate_feature_matrix(cands)
        y_s = np.array(
            [_label_internal_val_candidate(sid, c["x0"], c["y0"]) for c in cands],
            dtype=np.int32,
        )
        X_list.append(X_s)
        y_list.append(y_s)

    if not X_list:
        return {}

    X_all = np.vstack(X_list)
    y_all = np.concatenate(y_list)
    n_pos = int((y_all == 1).sum())
    n_neg = int((y_all == 0).sum())
    print(
        f"[Calibrator] Internal-val candidate set (split=train only): "
        f"total={len(y_all)} | pos={n_pos} | neg={n_neg}"
    )
    if n_pos < 5 or n_neg < 10:
        print("[Calibrator] Insufficient class balance; skipping LogisticRegression calibrator.")
        return {}

    scaler = StandardScaler()
    X_std = scaler.fit_transform(X_all)

    fitted = {}
    for key, c_val, cw in [
        ("lr_l2_c020", 0.20, None),
        ("lr_l2_c005", 0.05, None),
    ]:
        clf = LogisticRegression(
            C=c_val,
            penalty="l2",
            class_weight=cw,
            max_iter=1000,
            random_state=SEED,
        )
        clf.fit(X_std, y_all)
        probs_iv = clf.predict_proba(X_std)[:, 1]
        auc_iv = float(roc_auc_score(y_all, probs_iv))
        ap_iv = float(average_precision_score(y_all, probs_iv))
        print(
            f"[Calibrator] Fitted {key} (C={c_val}) on internal_val | "
            f"fit_AUC={auc_iv:.4f} | fit_AP={ap_iv:.4f}"
        )
        fitted[key] = {"scaler": scaler, "clf": clf}

    with open(WORKING_DIR / "candidate_calibrators.pkl", "wb") as f:
        pickle.dump(fitted, f)
    return fitted


def score_candidates_to_detections(candidates, level0_w, level0_h, fusion_cfg):
    """Convert raw multi-backbone Stage-1 + Stage-2 candidates into sorted [[p, x, y], ...] detections."""
    if not candidates:
        return []

    mode = fusion_cfg["mode"]
    w1 = float(fusion_cfg.get("w1", 0.45))
    w2 = float(fusion_cfg.get("w2", 0.55))
    w_tile = float(fusion_cfg.get("w_tile", 0.10))
    w_ctr = float(fusion_cfg.get("w_ctr", 0.55))
    min_emit = float(fusion_cfg.get("min_emit", 1e-4))
    size_damp = bool(fusion_cfg.get("size_damp", True))

    cal_probs = None
    cal_key = fusion_cfg.get("calibrator_key", None)
    if cal_key is not None and cal_key in CALIBRATOR_REGISTRY:
        bundle = CALIBRATOR_REGISTRY[cal_key]
        X_c = build_candidate_feature_matrix(candidates)
        cal_probs = bundle["clf"].predict_proba(bundle["scaler"].transform(X_c))[:, 1]

    dets = []
    for idx, c in enumerate(candidates):
        s1_map = 0.70 * float(c["s1_peak"]) + 0.30 * float(c["s1_p90"])
        s1_ctr = float(c.get("s1_center_peak", s1_map))
        s1_seg = (1.0 - w_ctr) * s1_map + w_ctr * s1_ctr
        s1_t = 0.5 * float(c["s1_tile"]) + 0.5 * float(c.get("s1_center_tile", c["s1_tile"]))
        s1_comb = (1.0 - w_tile) * s1_seg + w_tile * s1_t if w_tile > 0.0 else s1_seg
        s2_p = float(c["s2_prob"])

        if mode == "geo":
            p = (max(s1_comb, 1e-6) ** w1) * (max(s2_p, 1e-6) ** w2)
        elif mode == "logit":
            p = _sigmoid(w1 * _logit(s1_comb) + w2 * _logit(s2_p))
        elif mode == "linear":
            p = w1 * s1_comb + w2 * s2_p
        elif mode == "calibrator":
            p = float(cal_probs[idx]) if cal_probs is not None else _sigmoid(
                0.40 * _logit(s1_comb) + 0.60 * _logit(s2_p)
            )
        elif mode == "calibrator_blend":
            w_cal = float(fusion_cfg.get("w_cal", 0.50))
            p_base = _sigmoid(w1 * _logit(s1_comb) + w2 * _logit(s2_p))
            p_cal = float(cal_probs[idx]) if cal_probs is not None else p_base
            p = _sigmoid((1.0 - w_cal) * _logit(p_base) + w_cal * _logit(p_cal))
        else:
            raise ValueError(f"Unknown fusion mode: {mode}")

        if size_damp and mode not in ("calibrator",):
            if float(c["comp_diam_um"]) < 40.0 and s2_p < 0.55:
                p *= 0.70

        p = float(np.clip(p, 0.0, 1.0))
        if not math.isfinite(p) or p < min_emit:
            continue

        x = int(np.clip(int(c["x0"]), 0, level0_w - 1))
        y = int(np.clip(int(c["y0"]), 0, level0_h - 1))
        dets.append([round(p, 6), x, y])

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
# 8. Leak-Free Calibrator Fitting (internal_val_sids) & Official Validation FROC
# =============================================================================
iv_slide_ids = sorted(list(internal_val_sids))
print(
    f"[Step 3] Running unified inference on {len(iv_slide_ids)} internal_val slides "
    f"(strictly inside split=train) to fit leak-free L2 calibrator..."
)
iv_candidates_map = run_slide_set_inference(iv_slide_ids, desc="internal_val")
with open(WORKING_DIR / "internal_val_raw_candidates.json", "w") as f:
    json.dump(iv_candidates_map, f)

CALIBRATOR_REGISTRY.update(fit_leak_free_calibrators(iv_candidates_map))

val_slide_ids = val_df["slide_id"].tolist()
print(
    f"[Step 3] Running identical multi-backbone dual-scale inference on {len(val_slide_ids)} validation slides..."
)
val_candidates_map = run_slide_set_inference(val_slide_ids, desc="validation")

with open(WORKING_DIR / "val_raw_candidates.json", "w") as f:
    json.dump(val_candidates_map, f)

FUSION_CANDIDATES = [
    (
        "dual_geo_balanced",
        {
            "mode": "geo",
            "w1": 0.45,
            "w2": 0.55,
            "w_tile": 0.10,
            "w_ctr": 0.55,
            "min_emit": 1e-4,
            "size_damp": True,
        },
    ),
    (
        "dual_logit_blend",
        {
            "mode": "logit",
            "w1": 0.40,
            "w2": 0.60,
            "w_tile": 0.10,
            "w_ctr": 0.55,
            "min_emit": 1e-4,
            "size_damp": True,
        },
    ),
    (
        "dual_logit_s2heavy",
        {
            "mode": "logit",
            "w1": 0.30,
            "w2": 0.70,
            "w_tile": 0.10,
            "w_ctr": 0.60,
            "min_emit": 1e-4,
            "size_damp": True,
        },
    ),
]
if "lr_l2_c005" in CALIBRATOR_REGISTRY:
    FUSION_CANDIDATES.append(
        (
            "blend_logit_cal",
            {
                "mode": "calibrator_blend",
                "calibrator_key": "lr_l2_c005",
                "w1": 0.40,
                "w2": 0.60,
                "w_tile": 0.10,
                "w_ctr": 0.55,
                "w_cal": 0.50,
                "min_emit": 1e-4,
                "size_damp": True,
            },
        )
    )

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
