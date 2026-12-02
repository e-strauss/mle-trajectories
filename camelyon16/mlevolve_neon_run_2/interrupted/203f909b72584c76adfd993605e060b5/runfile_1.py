import os
os.sched_setaffinity(0, {8, 9, 40, 10, 41, 42, 11, 43, 12, 44, 13, 45, 14, 46, 15, 47})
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
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

import cv2
import lightgbm as lgb
import numpy as np
import pandas as pd
import requests
import tifffile
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from requests.adapters import HTTPAdapter
from scipy import ndimage
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from urllib3.util.retry import Retry

# ==============================================================================
# 1. GLOBAL CONFIGURATION, DEVICE & DETERMINISM
# ==============================================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# Respect executor-assigned process-local GPU (never alter CUDA_VISIBLE_DEVICES)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"

INPUT_DIR = "./input"
WORKING_DIR = "./working"
SUBMISSION_DIR = "./submission"
TISSUE_MASK_DIR = os.path.join(WORKING_DIR, "tissue_masks")
PATCH_BANK_DIR = os.path.join(WORKING_DIR, "patch_bank")

os.makedirs(WORKING_DIR, exist_ok=True)
os.makedirs(SUBMISSION_DIR, exist_ok=True)
os.makedirs(TISSUE_MASK_DIR, exist_ok=True)
os.makedirs(PATCH_BANK_DIR, exist_ok=True)

DATA_CONFIG = {
    "seed": SEED,
    "s3_region": "us-west-2",
    "default_mpp_l0": 0.243,
    "overview_target_mpp": 30.0,  # ~Level 7 overview for fast, accurate tissue masking
    "dense_target_mpp": 1.25,  # ~10x (Level 2): 200um micromet = ~160px cellular detail
    "mid_target_mpp": 1.0,  # ~10x (Level 2): architectural context
    "high_target_mpp": 0.5,  # ~20x (Level 1): nuclear morphology
    "dense_patch_size": 320,  # 320x320 @ 1.25 um/px = 400x400 um FOV
    "dual_patch_size": 224,  # 224x224 @ 0.5 um/px (20x) & 1.0 um/px (10x)
    "ignore_index": 255,
    "n_cv_folds": 5,
    # Sampling targets across all 216 split=train slides (~16,500 dense patches)
    "target_dense_pos_patches": 8000,
    "target_dense_neg_patches": 8500,
    "target_dual_pos_patches": 5500,
    "target_dual_neg_patches": 6500,
    "max_io_workers": 32,
    "jpeg_quality": 95,
    "header_block_size": 32 * 1024,  # 32 KB aligned S3 blocks for lightweight TIFF header streaming
    "block_cache_size": 64 * 1024,  # 64 KB aligned S3 range-read blocks
    "block_cache_blocks": 128,  # 8 MB LRU cache per reader
}

# Standard Ruifrok & Johnston (2001) H&E+DAB Optical Density Stain Matrix
# Rows: Hematoxylin, Eosin, Residual (DAB-orthogonal)
HE_STAIN_MATRIX = np.array(
    [
        [0.650, 0.704, 0.286],
        [0.072, 0.990, 0.105],
        [0.268, 0.570, 0.776],
    ],
    dtype=np.float32,
)
HE_STAIN_MATRIX /= np.linalg.norm(HE_STAIN_MATRIX, axis=1, keepdims=True)
HE_STAIN_INV = np.linalg.inv(HE_STAIN_MATRIX).astype(np.float32)
_UINT8_TO_OD_LUT = (
    -np.log10(np.maximum(np.arange(256, dtype=np.float32), 1.0) / 255.0)
).astype(np.float32)


# ==============================================================================
# 2. ZERO-DOWNLOAD ANONYMOUS S3 RANGE-READ STREAMING WSI READER
# ==============================================================================
_THREAD_LOCAL = threading.local()


def get_http_session() -> requests.Session:
    """Thread-local persistent HTTPS session with connection pooling & retries."""
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        retry = Retry(
            total=5,
            backoff_factor=0.4,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("HEAD", "GET"),
        )
        adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32, max_retries=retry)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _THREAD_LOCAL.session = sess
    return sess


def s3_uri_to_https(uri: str, region: str = "us-west-2") -> str:
    """Convert anonymous s3://bucket/key URI to direct regional HTTPS endpoint."""
    parsed = urlparse(uri)
    bucket = parsed.netloc
    key = parsed.path.lstrip("/")
    return f"https://{bucket}.s3.{region}.amazonaws.com/{key}"


class S3RangeFile(io.RawIOBase):
    """
    Seekable read-only file-like object over an anonymous S3 object using
    HTTP byte-range requests with an aligned LRU block cache.
    Never downloads whole slides locally.
    """

    def __init__(
        self,
        s3_uri: str,
        size: int = None,
        region: str = "us-west-2",
        block_size: int = 512 * 1024,
        max_blocks: int = 64,
        timeout: int = 45,
    ):
        self.s3_uri = s3_uri
        self.url = s3_uri_to_https(s3_uri, region=region)
        self.block_size = int(block_size)
        self.max_blocks = int(max_blocks)
        self.timeout = timeout
        self._pos = 0
        self._closed = False
        self._cache = OrderedDict()

        if size is not None and size > 0:
            self.size = int(size)
        else:
            resp = get_http_session().head(self.url, timeout=self.timeout)
            resp.raise_for_status()
            self.size = int(resp.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        self._cache.clear()
        self._closed = True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == io.SEEK_END:
            new_pos = self.size + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        self._pos = max(0, min(self.size, int(new_pos)))
        return self._pos

    def _fetch_range(self, start: int, end: int) -> bytes:
        """Fetch inclusive byte range [start, end] from S3."""
        headers = {"Range": f"bytes={start}-{end}"}
        resp = get_http_session().get(self.url, headers=headers, timeout=self.timeout)
        if resp.status_code not in (200, 206):
            resp.raise_for_status()
        return resp.content

    def _get_block(self, block_idx: int) -> bytes:
        if block_idx in self._cache:
            self._cache.move_to_end(block_idx)
            return self._cache[block_idx]
        start = block_idx * self.block_size
        end = min(self.size - 1, start + self.block_size - 1)
        data = self._fetch_range(start, end)
        self._cache[block_idx] = data
        if len(self._cache) > self.max_blocks:
            self._cache.popitem(last=False)
        return data

    def read_range_direct(self, start: int, length: int) -> bytes:
        """Direct coalesced byte-range fetch for batched tile reads."""
        if length <= 0 or start >= self.size:
            return b""
        end = min(self.size - 1, start + length - 1)
        b0 = start // self.block_size
        b1 = end // self.block_size
        if b0 == b1 and b0 in self._cache:
            self._cache.move_to_end(b0)
            blk = self._cache[b0]
            off = start - b0 * self.block_size
            return blk[off : off + (end - start + 1)]
        return self._fetch_range(start, end)

    def read(self, n: int = -1) -> bytes:
        if self._closed or self._pos >= self.size:
            return b""
        if n is None or n < 0:
            n = self.size - self._pos
        n = min(int(n), self.size - self._pos)
        if n == 0:
            return b""

        start = self._pos
        end = start + n - 1
        self._pos += n

        if n > 2 * self.block_size:
            return self._fetch_range(start, end)

        b_start = start // self.block_size
        b_end = end // self.block_size
        if b_start == b_end:
            blk = self._get_block(b_start)
            off = start - b_start * self.block_size
            return blk[off : off + n]

        chunks = []
        for b_idx in range(b_start, b_end + 1):
            blk = self._get_block(b_idx)
            blk_start = b_idx * self.block_size
            lo = max(start, blk_start) - blk_start
            hi = min(end + 1, blk_start + len(blk)) - blk_start
            chunks.append(blk[lo:hi])
        return b"".join(chunks)

    def readinto(self, b) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def _extract_mpp_from_page(page, default_mpp: float = 0.243) -> tuple:
    """Parse physical pixel spacing (mpp_x, mpp_y) in microns from TIFF tags."""
    mpp_x, mpp_y = None, None
    tags = page.tags

    res_unit_tag = tags.get("ResolutionUnit")
    x_res_tag = tags.get("XResolution")
    y_res_tag = tags.get("YResolution")
    if res_unit_tag is not None and x_res_tag is not None and y_res_tag is not None:
        unit = res_unit_tag.value
        unit_int = (
            int(unit)
            if isinstance(unit, (int, np.integer))
            else int(getattr(unit, "value", 0))
        )
        xv = x_res_tag.value
        yv = y_res_tag.value
        x_ppu = (xv[0] / xv[1]) if isinstance(xv, tuple) and xv[1] != 0 else float(xv)
        y_ppu = (yv[0] / yv[1]) if isinstance(yv, tuple) and yv[1] != 0 else float(yv)
        if x_ppu > 0 and y_ppu > 0:
            if unit_int == 3:  # centimeters -> 10,000 um/cm
                mpp_x = 10000.0 / x_ppu
                mpp_y = 10000.0 / y_ppu
            elif unit_int == 2:  # inches -> 25,400 um/inch
                mpp_x = 25400.0 / x_ppu
                mpp_y = 25400.0 / y_ppu

    if mpp_x is None or not (0.08 <= mpp_x <= 1.2):
        desc_tag = tags.get("ImageDescription")
        if desc_tag is not None and isinstance(desc_tag.value, str):
            desc = desc_tag.value
            m = re.search(r"MPP\s*=\s*([0-9.]+)", desc, re.IGNORECASE)
            if m:
                val = float(m.group(1))
                if 0.08 <= val <= 1.2:
                    mpp_x = mpp_y = val
            else:
                mx = re.search(r'PhysicalSizeX="([0-9.]+)"', desc)
                my = re.search(r'PhysicalSizeY="([0-9.]+)"', desc)
                if mx:
                    val_x = float(mx.group(1))
                    val_y = float(my.group(1)) if my else val_x
                    if 0.08 <= val_x <= 1.2:
                        mpp_x, mpp_y = val_x, val_y

    if mpp_x is None or not (0.08 <= mpp_x <= 1.2):
        mpp_x = default_mpp
    if mpp_y is None or not (0.08 <= mpp_y <= 1.2):
        mpp_y = mpp_x
    return float(mpp_x), float(mpp_y)


def _decode_tiff_tile_fallback(
    page, raw_bytes: bytes, tile_h: int, tile_w: int
) -> np.ndarray:
    """Fallback JPEG tile decoder merging TIFF JPEGTables if page.decode fails."""
    jtables = page.jpegtables
    if jtables and raw_bytes[:2] == b"\xff\xd8" and jtables[-2:] == b"\xff\xd9":
        merged = jtables[:-2] + raw_bytes[2:]
    else:
        merged = raw_bytes
    img = Image.open(io.BytesIO(merged)).convert("RGB")
    arr = np.asarray(img, dtype=np.uint8)
    if arr.shape[0] != tile_h or arr.shape[1] != tile_w:
        out = np.full((tile_h, tile_w, 3), 255, dtype=np.uint8)
        hh = min(tile_h, arr.shape[0])
        ww = min(tile_w, arr.shape[1])
        out[:hh, :ww] = arr[:hh, :ww]
        return out
    return arr


class S3SlideReader:
    """
    Multi-resolution CAMELYON16 BigTIFF reader streaming directly from S3 via
    coalesced tile byte-range requests. Supports exact physical MPP sampling.
    """

    def __init__(
        self,
        s3_uri: str,
        size_bytes: int = None,
        region: str = "us-west-2",
        block_size: int = 512 * 1024,
        max_blocks: int = 64,
    ):
        self.s3_uri = s3_uri
        self.fh = S3RangeFile(
            s3_uri=s3_uri,
            size=size_bytes,
            region=region,
            block_size=block_size,
            max_blocks=max_blocks,
        )
        self.tif = tifffile.TiffFile(self.fh)
        self.pages = self._discover_pyramid_pages()
        self.level_shapes = [self._page_hw(p) for p in self.pages]
        h0, w0 = self.level_shapes[0]
        self.height0, self.width0 = int(h0), int(w0)
        self.level_downsamples = [
            (self.width0 / float(w), self.height0 / float(h))
            for (h, w) in self.level_shapes
        ]
        self.mpp_x, self.mpp_y = _extract_mpp_from_page(
            self.pages[0], default_mpp=DATA_CONFIG["default_mpp_l0"]
        )
        self.level_mpps = [
            (self.mpp_x * ds_x, self.mpp_y * ds_y)
            for (ds_x, ds_y) in self.level_downsamples
        ]

    @staticmethod
    def _page_hw(page) -> tuple:
        shape = page.shape
        if len(shape) == 2:
            return int(shape[0]), int(shape[1])
        if len(shape) == 3:
            if shape[0] in (1, 3, 4) and shape[2] > 4:
                return int(shape[1]), int(shape[2])
            return int(shape[0]), int(shape[1])
        return int(shape[-3]), int(shape[-2])

    def _discover_pyramid_pages(self) -> list:
        """Extract strictly ordered pyramid pages, excluding macro/label images."""
        candidates = []
        if len(self.tif.series) > 0 and hasattr(self.tif.series[0], "levels"):
            lvl_pages = [
                lvl.pages[0] for lvl in self.tif.series[0].levels if len(lvl.pages) > 0
            ]
            if len(lvl_pages) > 1:
                candidates = lvl_pages

        all_pages = list(self.tif.pages)
        if len(candidates) <= 1 and len(all_pages) > 0:
            candidates = all_pages

        scored = []
        for p in candidates:
            h, w = self._page_hw(p)
            if h > 16 and w > 16:
                scored.append((h * w, h, w, p))
        scored.sort(key=lambda x: x[0], reverse=True)

        base_area, h0, w0, p0 = scored[0]
        base_aspect = w0 / float(h0)
        pyramid = [p0]
        prev_w, prev_h = w0, h0

        for area, h, w, p in scored[1:]:
            aspect = w / float(h)
            if abs(aspect - base_aspect) / max(base_aspect, 1e-6) <= 0.08:
                if w < prev_w and h < prev_h:
                    pyramid.append(p)
                    prev_w, prev_h = w, h
        return pyramid

    def select_level_for_mpp(self, target_mpp: float) -> int:
        """
        Choose the optimal pyramid level for a target physical spacing (um/px).
        Prefers the coarsest level whose mpp <= target_mpp * 1.15 to preserve detail
        without wasting bandwidth; otherwise picks the closest available level.
        """
        avg_mpps = [0.5 * (mx + my) for (mx, my) in self.level_mpps]
        valid = [i for i, m in enumerate(avg_mpps) if m <= target_mpp * 1.15]
        if valid:
            return valid[-1]
        return int(np.argmin([abs(m - target_mpp) for m in avg_mpps]))

    def get_metadata_dict(self) -> dict:
        return {
            "width0": self.width0,
            "height0": self.height0,
            "mpp_x": round(self.mpp_x, 6),
            "mpp_y": round(self.mpp_y, 6),
            "n_levels": len(self.pages),
            "level_shapes": [[int(h), int(w)] for (h, w) in self.level_shapes],
            "level_downsamples": [
                [round(dx, 6), round(dy, 6)] for (dx, dy) in self.level_downsamples
            ],
            "overview_level": self.select_level_for_mpp(
                DATA_CONFIG["overview_target_mpp"]
            ),
            "dense_level": self.select_level_for_mpp(DATA_CONFIG["dense_target_mpp"]),
            "mid_level": self.select_level_for_mpp(DATA_CONFIG["mid_target_mpp"]),
            "high_level": self.select_level_for_mpp(DATA_CONFIG["high_target_mpp"]),
        }

    def _normalize_rgb(self, arr: np.ndarray) -> np.ndarray:
        arr = np.squeeze(arr)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[2] > 4:
            arr = np.transpose(arr, (1, 2, 0))
        if arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        elif arr.shape[-1] > 3:
            arr = arr[..., :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(arr)

    def read_level_region(
        self, level: int, x: int, y: int, w: int, h: int
    ) -> np.ndarray:
        """
        Read a rectangular region [y:y+h, x:x+w] at pyramid `level` using coalesced
        tile byte-range reads. Out-of-bounds areas are padded with white (255).
        """
        page = self.pages[level]
        lvl_h, lvl_w = self.level_shapes[level]
        out = np.full((h, w, 3), 255, dtype=np.uint8)

        ix0 = max(0, int(x))
        iy0 = max(0, int(y))
        ix1 = min(lvl_w, int(x + w))
        iy1 = min(lvl_h, int(y + h))
        if ix1 <= ix0 or iy1 <= iy0:
            return out

        if not page.is_tiled or (lvl_h * lvl_w <= 1500 * 1500 and not page.is_tiled):
            full = self._normalize_rgb(page.asarray())
            out[iy0 - y : iy1 - y, ix0 - x : ix1 - x] = full[iy0:iy1, ix0:ix1]
            return out

        th = int(page.tilelength)
        tw = int(page.tilewidth)
        ntx = (lvl_w + tw - 1) // tw
        nty = (lvl_h + th - 1) // th
        is_planar = getattr(page, "planarconfig", 1) == 2

        tx0 = ix0 // tw
        tx1 = (ix1 - 1) // tw
        ty0 = iy0 // th
        ty1 = (iy1 - 1) // th

        offsets = page.dataoffsets
        bytecounts = page.databytecounts

        needed_tiles = []
        n_plane_tiles = ntx * nty
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                t_idx = ty * ntx + tx
                if is_planar:
                    for c in range(min(3, page.samplesperpixel)):
                        c_idx = c * n_plane_tiles + t_idx
                        if (
                            c_idx < len(offsets)
                            and offsets[c_idx] > 0
                            and bytecounts[c_idx] > 0
                        ):
                            needed_tiles.append(
                                (offsets[c_idx], bytecounts[c_idx], ty, tx, c_idx, c)
                            )
                else:
                    if (
                        t_idx < len(offsets)
                        and offsets[t_idx] > 0
                        and bytecounts[t_idx] > 0
                    ):
                        needed_tiles.append(
                            (offsets[t_idx], bytecounts[t_idx], ty, tx, t_idx, -1)
                        )

        if not needed_tiles:
            return out

        needed_tiles.sort(key=lambda item: item[0])
        max_gap = 256 * 1024
        max_span = 4 * 1024 * 1024
        groups = []
        cur_start = needed_tiles[0][0]
        cur_end = cur_start + needed_tiles[0][1]
        cur_items = [needed_tiles[0]]

        for item in needed_tiles[1:]:
            off, cnt = item[0], item[1]
            if off - cur_end <= max_gap and (off + cnt - cur_start) <= max_span:
                cur_end = max(cur_end, off + cnt)
                cur_items.append(item)
            else:
                groups.append((cur_start, cur_end - cur_start, cur_items))
                cur_start = off
                cur_end = off + cnt
                cur_items = [item]
        groups.append((cur_start, cur_end - cur_start, cur_items))

        for g_start, g_len, items in groups:
            blob = self.fh.read_range_direct(g_start, g_len)
            for off, cnt, ty, tx, t_idx, ch in items:
                rel = off - g_start
                raw = blob[rel : rel + cnt]
                if len(raw) == 0:
                    continue
                try:
                    decoded, _, _ = page.decode(raw, t_idx)
                    tile_arr = np.squeeze(decoded)
                except Exception:
                    tile_arr = _decode_tiff_tile_fallback(page, raw, th, tw)

                tile_y0 = ty * th
                tile_x0 = tx * tw
                cy0 = max(iy0, tile_y0)
                cy1 = min(iy1, tile_y0 + th)
                cx0 = max(ix0, tile_x0)
                cx1 = min(ix1, tile_x0 + tw)

                sy0, sy1 = cy0 - tile_y0, cy1 - tile_y0
                sx0, sx1 = cx0 - tile_x0, cx1 - tile_x0
                dy0, dy1 = cy0 - y, cy1 - y
                dx0, dx1 = cx0 - x, cx1 - x

                if ch >= 0:
                    out[dy0:dy1, dx0:dx1, ch] = tile_arr[sy0:sy1, sx0:sx1]
                else:
                    tile_rgb = self._normalize_rgb(tile_arr)
                    out[dy0:dy1, dx0:dx1] = tile_rgb[sy0:sy1, sx0:sx1]

        return out

    def read_overview(self, target_mpp: float = None) -> tuple:
        """Read entire slide at overview resolution (~30 um/px). Returns (rgb, level)."""
        if target_mpp is None:
            target_mpp = DATA_CONFIG["overview_target_mpp"]
        lvl = self.select_level_for_mpp(target_mpp)
        h, w = self.level_shapes[lvl]
        while lvl + 1 < len(self.pages) and max(h, w) > 2200:
            lvl += 1
            h, w = self.level_shapes[lvl]
        rgb = self.read_level_region(lvl, 0, 0, w, h)
        return rgb, lvl

    def read_physical_patch(
        self,
        center_x0: float,
        center_y0: float,
        out_size: int,
        target_mpp: float,
    ) -> tuple:
        """
        Read a square patch centered at Level-0 (center_x0, center_y0) normalized
        to exact physical spacing `target_mpp` (um/px) and resized to (out_size, out_size).
        Returns (rgb_patch, level0_bbox=(x0_min, y0_min, x0_max, y0_max)).
        """
        lvl = self.select_level_for_mpp(target_mpp)
        ds_x, ds_y = self.level_downsamples[lvl]

        span_x0 = out_size * target_mpp / self.mpp_x
        span_y0 = out_size * target_mpp / self.mpp_y
        x0_min = center_x0 - 0.5 * span_x0
        y0_min = center_y0 - 0.5 * span_y0

        read_w = max(1, int(round(span_x0 / ds_x)))
        read_h = max(1, int(round(span_y0 / ds_y)))
        rx = int(round(x0_min / ds_x))
        ry = int(round(y0_min / ds_y))

        raw_patch = self.read_level_region(lvl, rx, ry, read_w, read_h)
        if raw_patch.shape[0] != out_size or raw_patch.shape[1] != out_size:
            interp = cv2.INTER_AREA if read_w > out_size else cv2.INTER_LINEAR
            patch = cv2.resize(raw_patch, (out_size, out_size), interpolation=interp)
        else:
            patch = raw_patch

        exact_x0_min = rx * ds_x
        exact_y0_min = ry * ds_y
        exact_x0_max = (rx + read_w) * ds_x
        exact_y0_max = (ry + read_h) * ds_y
        return patch, (exact_x0_min, exact_y0_min, exact_x0_max, exact_y0_max)

    def close(self) -> None:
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


# ==============================================================================
# 3. H&E OPTICAL DENSITY DECONVOLUTION, TISSUE MASKING & PATHOLOGY FEATURES
# ==============================================================================
def rgb_to_hed_od(rgb: np.ndarray) -> np.ndarray:
    """
    Convert uint8 RGB image (H, W, 3) to Ruifrok-Johnston Optical Density
    stain concentrations [Hematoxylin, Eosin, Residual] float32.
    """
    if rgb.dtype == np.uint8:
        od = _UINT8_TO_OD_LUT[rgb]
    else:
        rgb_f = np.maximum(rgb.astype(np.float32), 1.0) / 255.0
        od = -np.log10(rgb_f)
    hed = od @ HE_STAIN_INV
    return hed.astype(np.float32, copy=False)


def hed_od_to_rgb(hed: np.ndarray) -> np.ndarray:
    """Reconstruct uint8 RGB image from HED optical density concentrations."""
    od = hed @ HE_STAIN_MATRIX
    od = np.clip(od, 0.0, 3.0)
    rgb = np.power(10.0, -od) * 255.0
    return np.clip(rgb, 0, 255).astype(np.uint8)


def compute_tissue_mask(overview_rgb: np.ndarray, mpp_overview: float) -> dict:
    """
    Unsupervised multi-criteria H&E tissue segmentation.
    Removes bright glass, black scanner borders, colored pathologist ink, and dust.
    Also extracts subcapsular distance-to-edge (um), Hematoxylin density map,
    and slide-level stain profile (using strictly image pixels, zero labels).
    """
    hsv = cv2.cvtColor(overview_rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)

    hed = rgb_to_hed_od(overview_rgb)
    h_od = np.maximum(hed[:, :, 0], 0.0)
    e_od = np.maximum(hed[:, :, 1], 0.0)
    res_od = np.abs(hed[:, :, 2])
    he_sum = h_od + e_od

    r = overview_rgb[:, :, 0].astype(np.float32)
    g = overview_rgb[:, :, 1].astype(np.float32)
    b = overview_rgb[:, :, 2].astype(np.float32)

    not_black = (r > 18) | (g > 18) | (b > 18)
    not_white = ~((r > 235) & (g > 235) & (b > 235))

    is_green_ink = (g > r + 18) & (g > b + 12)
    is_blue_ink = (b > r + 65) & (g > r + 15) & (val < 190)
    is_high_residual_ink = (res_od > 0.35) & (res_od > 0.75 * (he_sum + 1e-4))
    not_ink = ~(is_green_ink | is_blue_ink | is_high_residual_ink)

    valid_region = not_black & not_white & not_ink

    he_uint8 = np.clip(he_sum * 180.0, 0, 255).astype(np.uint8)
    valid_vals = he_uint8[valid_region]
    if valid_vals.size > 100:
        otsu_he, _ = cv2.threshold(
            valid_vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        he_thr = max(10.0, min(float(otsu_he) * 0.55, 28.0))
    else:
        he_thr = 12.0

    raw_mask = valid_region & ((he_uint8 >= he_thr) | ((sat >= 16) & (val < 232)))

    if raw_mask.mean() < 0.001:
        raw_mask = not_black & not_white & ((he_sum > 0.04) | (sat > 10))

    mask_u8 = raw_mask.astype(np.uint8)
    k_close = max(3, int(round(100.0 / max(mpp_overview, 1.0))) | 1)
    k_open = max(3, int(round(35.0 / max(mpp_overview, 1.0))) | 1)
    k_close = min(k_close, 15)
    k_open = min(k_open, 7)

    mask_u8 = cv2.morphologyEx(
        mask_u8,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)),
    )
    mask_u8 = cv2.morphologyEx(
        mask_u8,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)),
    )

    min_area_px = max(8, int(round(10000.0 / (mpp_overview**2))))
    num_labels, cc_labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_u8, connectivity=8
    )
    clean_mask = np.zeros_like(mask_u8)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area_px:
            clean_mask[cc_labels == lbl] = 1

    if clean_mask.sum() < 32 and mask_u8.sum() > 0:
        clean_mask = mask_u8

    dist_px = ndimage.distance_transform_edt(clean_mask > 0).astype(np.float32)
    dist_um = dist_px * float(mpp_overview)

    hema_smooth = cv2.GaussianBlur(h_od * clean_mask.astype(np.float32), (5, 5), 1.0)

    t_bool = clean_mask > 0
    if t_bool.sum() >= 20:
        h_vals = h_od[t_bool]
        e_vals = e_od[t_bool]
        rgb_t = overview_rgb[t_bool].astype(np.float32)
        stain_stats = {
            "tissue_fraction": float(t_bool.mean()),
            "tissue_area_mm2": float(t_bool.sum() * (mpp_overview**2) / 1e6),
            "h_median": float(np.median(h_vals)),
            "h_p90": float(np.percentile(h_vals, 90)),
            "h_iqr": float(np.percentile(h_vals, 75) - np.percentile(h_vals, 25)),
            "e_median": float(np.median(e_vals)),
            "e_p90": float(np.percentile(e_vals, 90)),
            "e_iqr": float(np.percentile(e_vals, 75) - np.percentile(e_vals, 25)),
            "rgb_mean": [float(x) for x in rgb_t.mean(axis=0)],
            "rgb_std": [float(x) for x in rgb_t.std(axis=0)],
        }
    else:
        stain_stats = {
            "tissue_fraction": 0.0,
            "tissue_area_mm2": 0.0,
            "h_median": 0.15,
            "h_p90": 0.45,
            "h_iqr": 0.15,
            "e_median": 0.15,
            "e_p90": 0.40,
            "e_iqr": 0.15,
            "rgb_mean": [190.0, 150.0, 185.0],
            "rgb_std": [35.0, 40.0, 30.0],
        }

    return {
        "tissue_mask": clean_mask.astype(np.uint8),
        "dist_um": np.clip(dist_um, 0, 65000).astype(np.float16),
        "hema_map": np.clip(hema_smooth, 0, 5.0).astype(np.float16),
        "stain_stats": stain_stats,
    }


PATHOLOGY_FEATURE_NAMES = [
    "tissue_frac",
    "h_mean",
    "h_std",
    "h_p50",
    "h_p75",
    "h_p90",
    "h_p95",
    "e_mean",
    "e_std",
    "e_p50",
    "e_p75",
    "e_p90",
    "res_mean",
    "res_p90",
    "he_ratio_mean",
    "he_ratio_p90",
    "nuclear_area_frac",
    "dark_nuclear_frac",
    "nuclear_blob_count",
    "nuclear_blob_mean_area",
    "nuclear_blob_std_area",
    "nuclear_blob_max_area",
    "laplacian_var_h",
    "sobel_mean_h",
    "sobel_p90_h",
    "local_var_h_mean",
    "rgb_r_mean",
    "rgb_g_mean",
    "rgb_b_mean",
    "hsv_s_mean",
    "hsv_v_mean",
    "hsv_v_std",
]


def extract_pathology_features(rgb_patch: np.ndarray) -> np.ndarray:
    """
    Extract 32 domain-engineered H&E cellular, stain-deconvolution, nuclear
    morphometry, and chromatin texture features from an RGB pathology patch.
    """
    hed = rgb_to_hed_od(rgb_patch)
    h_ch = np.maximum(hed[:, :, 0], 0.0)
    e_ch = np.maximum(hed[:, :, 1], 0.0)
    res_ch = np.abs(hed[:, :, 2])

    gray = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2GRAY)
    t_mask = (gray < 228) & (gray > 15)
    tissue_frac = float(t_mask.mean())

    h_t = h_ch[t_mask] if t_mask.sum() >= 32 else h_ch.ravel()
    e_t = e_ch[t_mask] if t_mask.sum() >= 32 else e_ch.ravel()
    res_t = res_ch[t_mask] if t_mask.sum() >= 32 else res_ch.ravel()

    h_p50, h_p75, h_p90, h_p95 = np.percentile(h_t, [50, 75, 90, 95])
    e_p50, e_p75, e_p90 = np.percentile(e_t, [50, 75, 90])
    res_p90 = float(np.percentile(res_t, 90))

    he_ratio = h_t / (e_t + 0.05)
    he_ratio_mean = float(np.mean(he_ratio))
    he_ratio_p90 = float(np.percentile(he_ratio, 90))

    nuc_thr = max(0.28, float(h_p50 + 0.55 * np.std(h_t)))
    nuc_bin = (h_ch > nuc_thr).astype(np.uint8)
    nuclear_area_frac = float(nuc_bin.mean())
    dark_nuclear_frac = float(
        (h_ch > max(0.45, float(h_p75 + 0.8 * np.std(h_t)))).mean()
    )

    n_cc, _, cc_stats, _ = cv2.connectedComponentsWithStats(nuc_bin, connectivity=8)
    if n_cc > 1:
        areas = cc_stats[1:, cv2.CC_STAT_AREA].astype(np.float32)
        valid_areas = areas[(areas >= 4.0) & (areas <= 2500.0)]
        if valid_areas.size > 0:
            blob_cnt = float(valid_areas.size)
            blob_mean = float(valid_areas.mean())
            blob_std = float(valid_areas.std())
            blob_max = float(valid_areas.max())
        else:
            blob_cnt = blob_mean = blob_std = blob_max = 0.0
    else:
        blob_cnt = blob_mean = blob_std = blob_max = 0.0

    lap = cv2.Laplacian(h_ch, cv2.CV_32F, ksize=3)
    lap_var = float(np.var(lap))
    sx = cv2.Sobel(h_ch, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(h_ch, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(sx * sx + sy * sy)
    sobel_mean = float(np.mean(grad_mag))
    sobel_p90 = float(np.percentile(grad_mag, 90))

    h_blur = cv2.blur(h_ch, (9, 9))
    h_sq_blur = cv2.blur(h_ch * h_ch, (9, 9))
    local_var_mean = float(np.mean(np.maximum(h_sq_blur - h_blur * h_blur, 0.0)))

    rgb_f = rgb_patch.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0

    feats = np.array(
        [
            tissue_frac,
            float(np.mean(h_t)),
            float(np.std(h_t)),
            float(h_p50),
            float(h_p75),
            float(h_p90),
            float(h_p95),
            float(np.mean(e_t)),
            float(np.std(e_t)),
            float(e_p50),
            float(e_p75),
            float(e_p90),
            float(np.mean(res_t)),
            res_p90,
            he_ratio_mean,
            he_ratio_p90,
            nuclear_area_frac,
            dark_nuclear_frac,
            blob_cnt,
            blob_mean,
            blob_std,
            blob_max,
            lap_var,
            sobel_mean,
            sobel_p90,
            local_var_mean,
            float(rgb_f[:, :, 0].mean()),
            float(rgb_f[:, :, 1].mean()),
            float(rgb_f[:, :, 2].mean()),
            float(hsv[:, :, 1].mean()),
            float(hsv[:, :, 2].mean()),
            float(hsv[:, :, 2].std()),
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


# ==============================================================================
# 4. ASAP XML PARSER & PARTIAL-ANNOTATION-SAFE MASK RASTERIZER (TRAIN ONLY)
# ==============================================================================
def parse_asap_xml_from_s3(annotation_uri: str, mpp_x: float, mpp_y: float) -> dict:
    """
    Fetch and parse an ASAP XML file directly from S3.
    Separates Tumor and Exclusion polygons in exact Level-0 float coordinates
    and catalogs each tumor lesion's physical size (macro / micro / itc).
    """
    url = s3_uri_to_https(annotation_uri, region=DATA_CONFIG["s3_region"])
    resp = get_http_session().get(url, timeout=45)
    resp.raise_for_status()
    root = ET.fromstring(resp.content)

    tumor_polys = []
    exclusion_polys = []
    lesion_catalog = []

    exclusion_names = {"exclusion", "_2", "normal", "exclude", "non-tumor"}

    for ann in root.findall(".//Annotation"):
        part_group = (ann.attrib.get("PartOfGroup") or "Tumor").strip()
        ann_type = (ann.attrib.get("Type") or "Polygon").strip().lower()
        if ann_type not in ("polygon", "spline", "rectangle"):
            continue

        coords_raw = []
        for c in ann.findall(".//Coordinate"):
            order = float(c.attrib.get("Order", len(coords_raw)))
            x = float(c.attrib["X"])
            y = float(c.attrib["Y"])
            coords_raw.append((order, x, y))

        if len(coords_raw) < 3:
            continue
        coords_raw.sort(key=lambda t: t[0])
        pts = [[x, y] for (_, x, y) in coords_raw]

        if part_group.lower() in exclusion_names:
            exclusion_polys.append(pts)
        else:
            tumor_polys.append(pts)
            arr = np.asarray(pts, dtype=np.float64)
            x0, y0 = float(arr[:, 0].min()), float(arr[:, 1].min())
            x1, y1 = float(arr[:, 0].max()), float(arr[:, 1].max())
            w_um = (x1 - x0) * mpp_x
            h_um = (y1 - y0) * mpp_y
            max_dim_um = float(math.hypot(w_um, h_um))
            xs = arr[:, 0] * mpp_x
            ys = arr[:, 1] * mpp_y
            area_um2 = 0.5 * abs(
                float(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1)))
            )
            equiv_diam_um = float(2.0 * math.sqrt(max(area_um2, 1.0) / math.pi))
            diam_metric = max(max_dim_um, equiv_diam_um)
            if diam_metric >= 2000.0:
                l_cat = "macro"
            elif diam_metric >= 200.0:
                l_cat = "micro"
            else:
                l_cat = "itc"

            lesion_catalog.append(
                {
                    "poly_idx": len(tumor_polys) - 1,
                    "bbox_l0": [x0, y0, x1, y1],
                    "centroid_l0": [float(arr[:, 0].mean()), float(arr[:, 1].mean())],
                    "area_um2": round(area_um2, 2),
                    "max_dim_um": round(max_dim_um, 2),
                    "equiv_diam_um": round(equiv_diam_um, 2),
                    "lesion_class": l_cat,
                }
            )

    return {
        "tumor_polys": tumor_polys,
        "exclusion_polys": exclusion_polys,
        "lesions": lesion_catalog,
    }


def rasterize_patch_mask(
    bbox_l0: tuple,
    out_size: int,
    tumor_polys: list,
    exclusion_polys: list,
    annotation_status: str,
) -> np.ndarray:
    """
    Rasterize exact pixel-aligned segmentation mask for a patch covering
    Level-0 bounding box (x0_min, y0_min, x0_max, y0_max).
      - 1: inside Tumor minus Exclusion
      - 0: verified normal (normal slides or complete positive slides)
      - 255 (IGNORE_INDEX): unannotated pixels on partial-annotation slides
    """
    x0_min, y0_min, x0_max, y0_max = bbox_l0
    bg_val = DATA_CONFIG["ignore_index"] if annotation_status == "partial" else 0
    mask = np.full((out_size, out_size), bg_val, dtype=np.uint8)

    if not tumor_polys:
        return mask

    sx = out_size / max(x0_max - x0_min, 1e-6)
    sy = out_size / max(y0_max - y0_min, 1e-6)

    def _draw_polys(polys, fill_val):
        drawn = []
        for poly in polys:
            arr = np.asarray(poly, dtype=np.float64)
            if (
                arr[:, 0].max() < x0_min
                or arr[:, 0].min() > x0_max
                or arr[:, 1].max() < y0_min
                or arr[:, 1].min() > y0_max
            ):
                continue
            local = np.empty_like(arr)
            local[:, 0] = (arr[:, 0] - x0_min) * sx
            local[:, 1] = (arr[:, 1] - y0_min) * sy
            drawn.append(np.round(local).astype(np.int32))
        if drawn:
            cv2.fillPoly(mask, drawn, int(fill_val))

    _draw_polys(tumor_polys, 1)
    if exclusion_polys:
        _draw_polys(exclusion_polys, bg_val)
    return mask


def point_in_tumor_polygons(
    x0: float, y0: float, tumor_polys: list, exclusion_polys: list
) -> bool:
    """Exact Level-0 point inclusion check for Tumor minus Exclusion."""
    in_tumor = False
    for poly in tumor_polys:
        arr = np.asarray(poly, dtype=np.float32)
        if (
            x0 < arr[:, 0].min()
            or x0 > arr[:, 0].max()
            or y0 < arr[:, 1].min()
            or y0 > arr[:, 1].max()
        ):
            continue
        if (
            cv2.pointPolygonTest(arr.reshape(-1, 1, 2), (float(x0), float(y0)), False)
            >= 0
        ):
            in_tumor = True
            break
    if not in_tumor:
        return False
    for poly in exclusion_polys:
        arr = np.asarray(poly, dtype=np.float32)
        if (
            x0 < arr[:, 0].min()
            or x0 > arr[:, 0].max()
            or y0 < arr[:, 1].min()
            or y0 > arr[:, 1].max()
        ):
            continue
        if (
            cv2.pointPolygonTest(arr.reshape(-1, 1, 2), (float(x0), float(y0)), False)
            >= 0
        ):
            return False
    return True


def rasterize_overview_tumor_mask(
    shape_hw: tuple,
    ds_x: float,
    ds_y: float,
    tumor_polys: list,
    exclusion_polys: list,
) -> np.ndarray:
    """Rasterize binary tumor mask at overview resolution for train sampling."""
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=np.uint8)
    if not tumor_polys:
        return mask
    t_scaled = [
        np.round(
            np.column_stack([np.asarray(p)[:, 0] / ds_x, np.asarray(p)[:, 1] / ds_y])
        ).astype(np.int32)
        for p in tumor_polys
    ]
    cv2.fillPoly(mask, t_scaled, 1)
    if exclusion_polys:
        e_scaled = [
            np.round(
                np.column_stack(
                    [np.asarray(p)[:, 0] / ds_x, np.asarray(p)[:, 1] / ds_y]
                )
            ).astype(np.int32)
            for p in exclusion_polys
        ]
        cv2.fillPoly(mask, e_scaled, 0)
    return mask


# ==============================================================================
# 5. PHYSICS-BASED HED STAIN & DIHEDRAL PATHOLOGY AUGMENTATION + ENCODER
# ==============================================================================
class PathologyAugmenter:
    """
    Domain-specific H&E pathology augmentation:
      - Exact D4 Dihedral group (all 8 90-degree rotations and flips)
      - Random scale-crop jitter (0.85-1.15) for dense image/mask pairs
      - Ruifrok-Johnston HED Optical Density stain perturbation (simulating
        cross-center Radboud <-> Utrecht staining shifts)
      - Mild illumination / contrast / Gaussian defocus simulation
    """

    def __init__(
        self,
        p_stain: float = 0.85,
        p_blur: float = 0.25,
        p_scale_crop: float = 0.65,
        scale_range: Tuple[float, float] = (0.85, 1.15),
    ):
        self.p_stain = p_stain
        self.p_blur = p_blur
        self.p_scale_crop = p_scale_crop
        self.scale_range = scale_range

    def apply_d4(self, arrays: list, rng: np.random.Generator = None) -> list:
        """Apply identical random D4 symmetry transform to a list of 2D/3D arrays."""
        k = int(rng.integers(0, 4)) if rng is not None else random.randint(0, 3)
        do_flip = (
            bool(rng.integers(0, 2)) if rng is not None else (random.random() < 0.5)
        )
        out = []
        for arr in arrays:
            x = np.rot90(arr, k=k, axes=(0, 1)) if k > 0 else arr
            if do_flip:
                x = np.flip(x, axis=1)
            out.append(np.ascontiguousarray(x))
        return out

    def apply_scale_crop_pair(
        self, rgb: np.ndarray, mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Random scale-crop jitter (0.85-1.15) preserving lesion presence and shape."""
        h, w = rgb.shape[:2]
        scale = random.uniform(self.scale_range[0], self.scale_range[1])
        if abs(scale - 1.0) < 0.015:
            return rgb, mask

        if scale > 1.0:
            crop_h = max(32, min(h, int(round(h / scale))))
            crop_w = max(32, min(w, int(round(w / scale))))
            has_pos = bool((mask == 1).any())
            best_y0 = random.randint(0, h - crop_h)
            best_x0 = random.randint(0, w - crop_w)
            if has_pos:
                for _ in range(4):
                    cy0 = random.randint(0, h - crop_h)
                    cx0 = random.randint(0, w - crop_w)
                    if (mask[cy0 : cy0 + crop_h, cx0 : cx0 + crop_w] == 1).any():
                        best_y0, best_x0 = cy0, cx0
                        break
                else:
                    pys, pxs = np.where(mask == 1)
                    pick = random.randint(0, len(pys) - 1)
                    best_y0 = int(
                        np.clip(int(pys[pick]) - crop_h // 2, 0, h - crop_h)
                    )
                    best_x0 = int(
                        np.clip(int(pxs[pick]) - crop_w // 2, 0, w - crop_w)
                    )
            rgb_c = rgb[best_y0 : best_y0 + crop_h, best_x0 : best_x0 + crop_w]
            mask_c = mask[best_y0 : best_y0 + crop_h, best_x0 : best_x0 + crop_w]
            rgb_out = cv2.resize(rgb_c, (w, h), interpolation=cv2.INTER_LINEAR)
            mask_out = cv2.resize(mask_c, (w, h), interpolation=cv2.INTER_NEAREST)
            return np.ascontiguousarray(rgb_out), np.ascontiguousarray(mask_out)

        new_h = max(32, min(h, int(round(h * scale))))
        new_w = max(32, min(w, int(round(w * scale))))
        rgb_s = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
        mask_s = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        top = random.randint(0, h - new_h)
        bottom = h - new_h - top
        left = random.randint(0, w - new_w)
        right = w - new_w - left
        rgb_out = cv2.copyMakeBorder(
            rgb_s, top, bottom, left, right, cv2.BORDER_REFLECT_101
        )
        mask_out = cv2.copyMakeBorder(
            mask_s, top, bottom, left, right, cv2.BORDER_REFLECT_101
        )
        return np.ascontiguousarray(rgb_out), np.ascontiguousarray(mask_out)

    def perturb_hed_stain(
        self, rgb: np.ndarray, rng: np.random.Generator = None
    ) -> np.ndarray:
        """Perturb Hematoxylin & Eosin stain concentration and offset in OD space."""
        u = (
            (lambda lo, hi: float(rng.uniform(lo, hi)))
            if rng is not None
            else random.uniform
        )
        hed = rgb_to_hed_od(rgb)
        alpha = np.array(
            [u(0.75, 1.30), u(0.75, 1.30), u(0.85, 1.15)], dtype=np.float32
        )
        beta = np.array(
            [u(-0.06, 0.06), u(-0.06, 0.06), u(-0.03, 0.03)], dtype=np.float32
        )
        hed_aug = hed * alpha.reshape(1, 1, 3) + beta.reshape(1, 1, 3)
        rgb_aug = hed_od_to_rgb(hed_aug)

        gain = u(0.92, 1.08)
        bias = u(-8.0, 8.0)
        rgb_aug = np.clip(rgb_aug.astype(np.float32) * gain + bias, 0, 255).astype(
            np.uint8
        )
        return rgb_aug

    def __call__(
        self, rgb: np.ndarray, mask: np.ndarray = None, paired_rgb: np.ndarray = None
    ):
        items = [rgb]
        if mask is not None:
            items.append(mask)
        if paired_rgb is not None:
            items.append(paired_rgb)
        transformed = self.apply_d4(items)

        idx = 0
        rgb_out = transformed[idx]
        idx += 1
        mask_out = transformed[idx] if mask is not None else None
        if mask is not None:
            idx += 1
        paired_out = transformed[idx] if paired_rgb is not None else None

        if mask_out is not None and random.random() < self.p_scale_crop:
            rgb_out, mask_out = self.apply_scale_crop_pair(rgb_out, mask_out)

        if random.random() < self.p_stain:
            seed_val = random.randint(0, 2**31 - 1)
            rgb_out = self.perturb_hed_stain(rgb_out, np.random.default_rng(seed_val))
            if paired_out is not None:
                paired_out = self.perturb_hed_stain(
                    paired_out, np.random.default_rng(seed_val)
                )

        if random.random() < self.p_blur:
            sigma = random.uniform(0.3, 1.0)
            rgb_out = cv2.GaussianBlur(rgb_out, (3, 3), sigma)
            if paired_out is not None:
                paired_out = cv2.GaussianBlur(paired_out, (3, 3), sigma)

        if mask is not None:
            return rgb_out, mask_out
        if paired_rgb is not None:
            return rgb_out, paired_out
        return rgb_out


def build_5ch_pathology_tensor(rgb: np.ndarray, stats: dict) -> np.ndarray:
    """
    Create standardized 5-channel pathology tensor (5, H, W) float32:
      - Channels 0..2: ImageNet-normalized RGB (compatible with pretrained backbones)
      - Channels 3..4: Train-split standardized Hematoxylin & Eosin Optical Density
    """
    rgb_f = rgb.astype(np.float32) / 255.0
    rgb_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    rgb_std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    rgb_norm = (rgb_f - rgb_mean) / rgb_std

    hed = rgb_to_hed_od(rgb)
    h_norm = (hed[:, :, 0] - stats["hed_h_mean"]) / max(stats["hed_h_std"], 1e-4)
    e_norm = (hed[:, :, 1] - stats["hed_e_mean"]) / max(stats["hed_e_std"], 1e-4)
    h_norm = np.clip(h_norm, -4.0, 5.0)
    e_norm = np.clip(e_norm, -4.0, 5.0)

    stacked = np.concatenate([rgb_norm, h_norm[..., None], e_norm[..., None]], axis=-1)
    return np.transpose(stacked, (2, 0, 1)).astype(np.float32)


# ==============================================================================
# 6. INDEXED BINARY PATCH BANK WRITER / READER (COMPACT & FAST MULTIPROCESSING)
# ==============================================================================
class IndexedBlobWriter:
    """Append-only binary blob writer for compact JPEG/PNG patch storage."""

    def __init__(self, bin_path: str, idx_path: str):
        self.bin_path = bin_path
        self.idx_path = idx_path
        self._fp = open(bin_path, "wb")
        self._offsets = []
        self._lengths = []
        self._cursor = 0

    def append_bytes(self, data: bytes) -> int:
        n = len(data)
        self._fp.write(data)
        self._offsets.append(self._cursor)
        self._lengths.append(n)
        self._cursor += n
        return len(self._offsets) - 1

    def close(self) -> None:
        self._fp.close()
        idx_arr = np.column_stack(
            [
                np.asarray(self._offsets, dtype=np.int64),
                np.asarray(self._lengths, dtype=np.int64),
            ]
        )
        np.save(self.idx_path, idx_arr)


class IndexedBlobReader:
    """Process-safe O(1) random-access reader for indexed binary patch blobs."""

    def __init__(self, bin_path: str, idx_path: str):
        self.bin_path = bin_path
        self.index = np.load(idx_path)
        self._fp = None
        self._pid = None

    def __len__(self) -> int:
        return int(self.index.shape[0])

    def _ensure_open(self):
        pid = os.getpid()
        if self._fp is None or self._pid != pid:
            if self._fp is not None:
                try:
                    self._fp.close()
                except Exception:
                    pass
            self._fp = open(self.bin_path, "rb")
            self._pid = pid

    def close(self) -> None:
        if self._fp is not None:
            try:
                self._fp.close()
            except Exception:
                pass
            self._fp = None
            self._pid = None

    def read_rgb(self, i: int) -> np.ndarray:
        self._ensure_open()
        off, length = int(self.index[i, 0]), int(self.index[i, 1])
        self._fp.seek(off)
        buf = np.frombuffer(self._fp.read(length), dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def read_mask(self, i: int) -> np.ndarray:
        self._ensure_open()
        off, length = int(self.index[i, 0]), int(self.index[i, 1])
        self._fp.seek(off)
        buf = np.frombuffer(self._fp.read(length), dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def encode_rgb_jpeg(rgb: np.ndarray, quality: int = 95) -> bytes:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode RGB patch to JPEG")
    return enc.tobytes()


def encode_mask_png(mask: np.ndarray) -> bytes:
    ok, enc = cv2.imencode(".png", mask)
    if not ok:
        raise RuntimeError("Failed to encode mask to PNG")
    return enc.tobytes()


# ==============================================================================
# 7. STEP 1 EXECUTION: LOAD MANIFESTS, SPLIT, STREAM HEADERS & TISSUE MASKS
# ==============================================================================
t_step1_start = time.time()
print(
    "[Step 1] Loading manifests and enforcing strict train/validation/test isolation..."
)

full_train_df = pd.read_csv(os.path.join(INPUT_DIR, "train.csv"))
test_df = pd.read_csv(os.path.join(INPUT_DIR, "test.csv"))
sample_sub_df = pd.read_csv(os.path.join(INPUT_DIR, "sample_submission.csv"))

assert list(test_df["slide_id"]) == list(
    sample_sub_df["slide_id"]
), "test.csv slide_id order must exactly match sample_submission.csv"

# Strict split FIRST before any processing or stateful fitting
train_df = (
    full_train_df[full_train_df["split"] == "train"].copy().reset_index(drop=True)
)
val_df = (
    full_train_df[full_train_df["split"] == "validation"].copy().reset_index(drop=True)
)
test_df = test_df.copy().reset_index(drop=True)

# Assign 5-fold slide-disjoint CV strictly inside split=train
strat_key = (
    train_df["center_id"].astype(str)
    + "_"
    + train_df["tumor_type"].astype(str)
    + "_"
    + train_df["annotation_status"].astype(str)
)
skf = StratifiedKFold(
    n_splits=DATA_CONFIG["n_cv_folds"], shuffle=True, random_state=SEED
)
train_df["cv_fold"] = -1
for fold_idx, (_, val_idx) in enumerate(skf.split(train_df, strat_key)):
    train_df.loc[val_idx, "cv_fold"] = fold_idx
assert (train_df["cv_fold"] >= 0).all()

print(
    f"[Step 1] Splits ready | train={len(train_df)} "
    f"(pos={(train_df['label']==1).sum()}, partial={(train_df['annotation_status']=='partial').sum()}), "
    f"val={len(val_df)}, test={len(test_df)}"
)


def _process_slide_header_and_tissue(row_info: tuple) -> tuple:
    slide_id, image_uri, size_bytes = row_info
    mask_npz_path = os.path.join(TISSUE_MASK_DIR, f"{slide_id}.npz")
    with S3SlideReader(
        s3_uri=image_uri,
        size_bytes=int(size_bytes),
        region=DATA_CONFIG["s3_region"],
        block_size=DATA_CONFIG["header_block_size"],
        max_blocks=DATA_CONFIG["block_cache_blocks"],
    ) as reader:
        meta = reader.get_metadata_dict()
        overview_rgb, ov_lvl = reader.read_overview(DATA_CONFIG["overview_target_mpp"])
        ov_mpp = 0.5 * (reader.level_mpps[ov_lvl][0] + reader.level_mpps[ov_lvl][1])
        tissue_info = compute_tissue_mask(overview_rgb, mpp_overview=ov_mpp)

        meta["overview_level"] = int(ov_lvl)
        meta["overview_mpp"] = round(float(ov_mpp), 5)
        meta["overview_shape"] = [
            int(overview_rgb.shape[0]),
            int(overview_rgb.shape[1]),
        ]
        meta["stain_stats"] = tissue_info["stain_stats"]

        np.savez_compressed(
            mask_npz_path,
            tissue_mask=tissue_info["tissue_mask"],
            dist_um=tissue_info["dist_um"],
            hema_map=tissue_info["hema_map"],
        )
    return slide_id, meta


all_slide_jobs = []
for df_part in (train_df, val_df, test_df):
    for _, r in df_part.iterrows():
        all_slide_jobs.append(
            (r["slide_id"], r["image_uri"], int(r["image_size_bytes"]))
        )

slide_metadata = {}
t0 = time.time()
with ThreadPoolExecutor(max_workers=DATA_CONFIG["max_io_workers"]) as ex:
    futures = {
        ex.submit(_process_slide_header_and_tissue, job): job[0]
        for job in all_slide_jobs
    }
    failed = []
    for fut in as_completed(futures):
        sid = futures[fut]
        try:
            _, meta = fut.result()
            slide_metadata[sid] = meta
        except Exception as exc:
            failed.append((sid, str(exc)))

if failed:
    for sid, _ in failed:
        job = next(j for j in all_slide_jobs if j[0] == sid)
        _, meta = _process_slide_header_and_tissue(job)
        slide_metadata[sid] = meta

with open(os.path.join(WORKING_DIR, "slide_metadata.json"), "w") as f:
    json.dump(slide_metadata, f)

print(
    f"[Step 1] Streamed headers & built H&E tissue masks for {len(slide_metadata)} slides "
    f"in {time.time() - t0:.1f}s"
)

# Parse ASAP XML annotations STRICTLY for split=train positives ONLY
train_pos_df = train_df[train_df["label"] == 1].reset_index(drop=True)


def _fetch_train_annotation(row_dict: dict) -> tuple:
    sid = row_dict["slide_id"]
    ann_uri = row_dict["annotation_uri"]
    meta = slide_metadata[sid]
    ann = parse_asap_xml_from_s3(ann_uri, meta["mpp_x"], meta["mpp_y"])
    ann["annotation_status"] = row_dict["annotation_status"]
    ann["tumor_type"] = row_dict["tumor_type"]
    return sid, ann


train_annotations = {}
t0 = time.time()
with ThreadPoolExecutor(max_workers=DATA_CONFIG["max_io_workers"]) as ex:
    futures = {
        ex.submit(_fetch_train_annotation, r.to_dict()): r["slide_id"]
        for _, r in train_pos_df.iterrows()
    }
    for fut in as_completed(futures):
        sid, ann = fut.result()
        train_annotations[sid] = ann

with open(os.path.join(WORKING_DIR, "train_annotations.json"), "w") as f:
    json.dump(train_annotations, f)

n_macro = sum(
    1
    for a in train_annotations.values()
    for l in a["lesions"]
    if l["lesion_class"] == "macro"
)
n_micro = sum(
    1
    for a in train_annotations.values()
    for l in a["lesions"]
    if l["lesion_class"] == "micro"
)
n_itc = sum(
    1
    for a in train_annotations.values()
    for l in a["lesions"]
    if l["lesion_class"] == "itc"
)
print(
    f"[Step 1] Parsed {len(train_annotations)} train-only XMLs in {time.time() - t0:.1f}s | "
    f"Lesions: macro={n_macro}, micro={n_micro}, itc={n_itc}"
)


# ==============================================================================
# 8. BALANCED MULTI-SCALE SAMPLING PLAN (STRICTLY ON SPLIT=TRAIN)
# ==============================================================================
def _sample_polygon_boundary_points(
    poly: list, n_pts: int, rng: np.random.Generator
) -> list:
    """Sample points uniformly along polygon perimeter with mild perpendicular jitter."""
    arr = np.asarray(poly, dtype=np.float64)
    if len(arr) < 2:
        return []
    nxt = np.roll(arr, -1, axis=0)
    seg_lens = np.hypot(nxt[:, 0] - arr[:, 0], nxt[:, 1] - arr[:, 1])
    total = float(seg_lens.sum())
    if total <= 1e-3:
        return [(float(arr[0, 0]), float(arr[0, 1]))]
    cum = np.cumsum(seg_lens) / total
    u_vals = rng.random(n_pts)
    pts = []
    for u in u_vals:
        idx = int(np.searchsorted(cum, u))
        idx = min(idx, len(arr) - 1)
        t = rng.random()
        px = arr[idx, 0] + t * (nxt[idx, 0] - arr[idx, 0])
        py = arr[idx, 1] + t * (nxt[idx, 1] - arr[idx, 1])
        pts.append((float(px), float(py)))
    return pts


def _build_slide_sampling_plan(
    row: pd.Series,
    n_dense_quota: int,
    n_dual_quota: int,
    rng: np.random.Generator,
) -> tuple:
    """
    Generate Level-0 patch center coordinates for one training slide:
      - Positive slides: lesion-balanced interior (micromet-boosted) + boundary rings
        + safe distant negatives (ONLY on complete slides, NEVER partial).
      - Normal slides: high-Hematoxylin hard negatives (germinal centers),
        subcapsular border negatives, and uniform diverse normal tissue.
    """
    sid = row["slide_id"]
    label = int(row["label"])
    ann_status = str(row["annotation_status"])
    meta = slide_metadata[sid]
    ov_lvl = meta["overview_level"]
    ds_x, ds_y = meta["level_downsamples"][ov_lvl]
    mpp_x, mpp_y = meta["mpp_x"], meta["mpp_y"]

    npz = np.load(os.path.join(TISSUE_MASK_DIR, f"{sid}.npz"))
    tissue_mask = npz["tissue_mask"]
    dist_um = npz["dist_um"].astype(np.float32)
    hema_map = npz["hema_map"].astype(np.float32)

    dense_plan = []
    dual_plan = []

    def _pick_ov_pixels(cond_mask: np.ndarray, k: int) -> list:
        ys, xs = np.where(cond_mask)
        if ys.size == 0 or k <= 0:
            return []
        sel = rng.choice(ys.size, size=k, replace=(ys.size < k))
        out = []
        for idx in sel:
            cx = (float(xs[idx]) + rng.random()) * ds_x
            cy = (float(ys[idx]) + rng.random()) * ds_y
            out.append((cx, cy))
        return out

    if label == 1:
        ann = train_annotations[sid]
        t_polys = ann["tumor_polys"]
        e_polys = ann["exclusion_polys"]
        lesions = ann["lesions"]
        ov_tumor = rasterize_overview_tumor_mask(
            tissue_mask.shape, ds_x, ds_y, t_polys, e_polys
        )

        if lesions:
            weights = []
            for les in lesions:
                if les["lesion_class"] == "micro":
                    w = 3.5
                elif les["lesion_class"] == "macro":
                    w = 2.5 + 0.35 * math.log10(max(les["area_um2"] / 1e6, 1.0) + 1.0)
                else:
                    w = 1.0
                weights.append(w)
            weights = np.asarray(weights, dtype=np.float64)
            weights /= weights.sum()

            n_safe_neg_dense = (
                int(round(n_dense_quota * 0.16)) if ann_status == "complete" else 0
            )
            n_pos_dense = n_dense_quota - n_safe_neg_dense
            n_bound_dense = int(round(n_pos_dense * 0.38))
            n_inter_dense = n_pos_dense - n_bound_dense

            # Guarantee >=2 dense patches (1 interior + 1 boundary) per non-ITC lesion
            les_counts_inter = np.zeros(len(lesions), dtype=np.int64)
            les_counts_bound = np.zeros(len(lesions), dtype=np.int64)
            non_itc_idx = [
                i for i, les in enumerate(lesions) if les["lesion_class"] != "itc"
            ]
            for i in non_itc_idx:
                les_counts_inter[i] = 1
                les_counts_bound[i] = 1

            rem_inter = max(0, n_inter_dense - int(les_counts_inter.sum()))
            rem_bound = max(0, n_bound_dense - int(les_counts_bound.sum()))
            if rem_inter > 0:
                les_counts_inter += rng.multinomial(rem_inter, weights)
            if rem_bound > 0:
                les_counts_bound += rng.multinomial(rem_bound, weights)

            for les, k_in, k_bd in zip(lesions, les_counts_inter, les_counts_bound):
                poly = t_polys[les["poly_idx"]]
                bx0, by0, bx1, by1 = les["bbox_l0"]
                ox0 = max(0, int(bx0 / ds_x))
                oy0 = max(0, int(by0 / ds_y))
                ox1 = min(ov_tumor.shape[1], int(math.ceil(bx1 / ds_x)) + 1)
                oy1 = min(ov_tumor.shape[0], int(math.ceil(by1 / ds_y)) + 1)
                sub_t = ov_tumor[oy0:oy1, ox0:ox1] > 0
                sub_ys, sub_xs = np.where(sub_t)
                in_jitter_um = 100.0 if les["lesion_class"] == "macro" else 75.0

                for _ in range(int(k_in)):
                    if sub_ys.size > 0:
                        j = int(rng.integers(0, sub_ys.size))
                        cx = (ox0 + float(sub_xs[j]) + rng.random()) * ds_x
                        cy = (oy0 + float(sub_ys[j]) + rng.random()) * ds_y
                    else:
                        cx, cy = les["centroid_l0"]
                    cx += rng.uniform(-in_jitter_um, in_jitter_um) / mpp_x
                    cy += rng.uniform(-in_jitter_um, in_jitter_um) / mpp_y
                    dense_plan.append((cx, cy, f"tumor_interior_{les['lesion_class']}"))

                if k_bd > 0:
                    b_pts = _sample_polygon_boundary_points(poly, int(k_bd), rng)
                    for bx, by in b_pts:
                        bx += rng.uniform(-75.0, 75.0) / mpp_x
                        by += rng.uniform(-75.0, 75.0) / mpp_y
                        dense_plan.append(
                            (bx, by, f"tumor_boundary_{les['lesion_class']}")
                        )

            if n_safe_neg_dense > 0:
                buf_px = max(3, int(round(350.0 / max(meta["overview_mpp"], 1.0))))
                dil_k = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (2 * buf_px + 1, 2 * buf_px + 1)
                )
                near_tumor = cv2.dilate(ov_tumor, dil_k) > 0
                safe_neg = (tissue_mask > 0) & (~near_tumor)
                for cx, cy in _pick_ov_pixels(safe_neg, n_safe_neg_dense):
                    dense_plan.append((cx, cy, "pos_slide_safe_neg"))

            n_neg_dual = (
                int(round(n_dual_quota * 0.14)) if ann_status == "complete" else 0
            )
            n_pos_dual = n_dual_quota - n_neg_dual

            # Guarantee >=2 dual-scale patches per non-ITC lesion before distributing remainder
            les_counts_dual = np.zeros(len(lesions), dtype=np.int64)
            for i in non_itc_idx:
                les_counts_dual[i] = 2
            rem_dual = max(0, n_pos_dual - int(les_counts_dual.sum()))
            if rem_dual > 0:
                les_counts_dual += rng.multinomial(rem_dual, weights)

            for les, k_d in zip(lesions, les_counts_dual):
                if k_d <= 0:
                    continue
                bx0, by0, bx1, by1 = les["bbox_l0"]
                ox0 = max(0, int(bx0 / ds_x))
                oy0 = max(0, int(by0 / ds_y))
                ox1 = min(ov_tumor.shape[1], int(math.ceil(bx1 / ds_x)) + 1)
                oy1 = min(ov_tumor.shape[0], int(math.ceil(by1 / ds_y)) + 1)
                sub_t = ov_tumor[oy0:oy1, ox0:ox1] > 0
                sub_ys, sub_xs = np.where(sub_t)

                picked = 0
                attempts = 0
                while picked < int(k_d) and attempts < int(k_d) * 8 + 20:
                    attempts += 1
                    if sub_ys.size > 0 and attempts <= int(k_d) * 5 + 10:
                        j = int(rng.integers(0, sub_ys.size))
                        cx = (ox0 + float(sub_xs[j]) + rng.random()) * ds_x
                        cy = (oy0 + float(sub_ys[j]) + rng.random()) * ds_y
                    else:
                        cx = rng.uniform(bx0, max(bx0 + 1.0, bx1))
                        cy = rng.uniform(by0, max(by0 + 1.0, by1))
                    if point_in_tumor_polygons(cx, cy, t_polys, e_polys):
                        dual_plan.append((cx, cy, 1, f"dual_pos_{les['lesion_class']}"))
                        picked += 1
                while picked < min(2, int(k_d)) and point_in_tumor_polygons(
                    les["centroid_l0"][0], les["centroid_l0"][1], t_polys, e_polys
                ):
                    dual_plan.append(
                        (
                            les["centroid_l0"][0],
                            les["centroid_l0"][1],
                            1,
                            f"dual_pos_{les['lesion_class']}",
                        )
                    )
                    picked += 1

            if n_neg_dual > 0:
                buf_in = max(2, int(round(160.0 / max(meta["overview_mpp"], 1.0))))
                buf_out = max(
                    buf_in + 3, int(round(650.0 / max(meta["overview_mpp"], 1.0)))
                )
                d_in = (
                    cv2.dilate(
                        ov_tumor,
                        cv2.getStructuringElement(
                            cv2.MORPH_ELLIPSE, (2 * buf_in + 1, 2 * buf_in + 1)
                        ),
                    )
                    > 0
                )
                d_out = (
                    cv2.dilate(
                        ov_tumor,
                        cv2.getStructuringElement(
                            cv2.MORPH_ELLIPSE, (2 * buf_out + 1, 2 * buf_out + 1)
                        ),
                    )
                    > 0
                )
                peri_ring = (tissue_mask > 0) & d_out & (~d_in)
                if peri_ring.sum() < 10:
                    peri_ring = (tissue_mask > 0) & (~d_in)
                for cx, cy in _pick_ov_pixels(peri_ring, n_neg_dual):
                    if not point_in_tumor_polygons(cx, cy, t_polys, e_polys):
                        dual_plan.append((cx, cy, 0, "dual_peritumoral_neg"))
    else:
        t_bool = tissue_mask > 0
        if t_bool.sum() == 0:
            return dense_plan, dual_plan

        hema_vals = hema_map[t_bool]
        hema_p75 = float(np.percentile(hema_vals, 75))
        high_hema_mask = t_bool & (hema_map >= hema_p75)
        subcapsular_mask = t_bool & (dist_um > 0) & (dist_um <= 400.0)
        if high_hema_mask.sum() < 10:
            high_hema_mask = t_bool
        if subcapsular_mask.sum() < 10:
            subcapsular_mask = t_bool

        n_d_hema = int(round(n_dense_quota * 0.45))
        n_d_edge = int(round(n_dense_quota * 0.25))
        n_d_unif = max(0, n_dense_quota - n_d_hema - n_d_edge)

        for cx, cy in _pick_ov_pixels(high_hema_mask, n_d_hema):
            dense_plan.append((cx, cy, "neg_high_hema"))
        for cx, cy in _pick_ov_pixels(subcapsular_mask, n_d_edge):
            dense_plan.append((cx, cy, "neg_subcapsular"))
        for cx, cy in _pick_ov_pixels(t_bool, n_d_unif):
            dense_plan.append((cx, cy, "neg_uniform"))

        n_u_hema = int(round(n_dual_quota * 0.50))
        n_u_edge = int(round(n_dual_quota * 0.25))
        n_u_unif = max(0, n_dual_quota - n_u_hema - n_u_edge)

        for cx, cy in _pick_ov_pixels(high_hema_mask, n_u_hema):
            dual_plan.append((cx, cy, 0, "dual_neg_high_hema"))
        for cx, cy in _pick_ov_pixels(subcapsular_mask, n_u_edge):
            dual_plan.append((cx, cy, 0, "dual_neg_subcapsular"))
        for cx, cy in _pick_ov_pixels(t_bool, n_u_unif):
            dual_plan.append((cx, cy, 0, "dual_neg_uniform"))

    return dense_plan, dual_plan


n_pos_slides = int((train_df["label"] == 1).sum())
n_neg_slides = int((train_df["label"] == 0).sum())

dense_quota_pos = int(
    math.ceil(DATA_CONFIG["target_dense_pos_patches"] / max(n_pos_slides, 1))
)
dense_quota_neg = int(
    math.ceil(DATA_CONFIG["target_dense_neg_patches"] / max(n_neg_slides, 1))
)
dual_quota_pos = int(
    math.ceil(DATA_CONFIG["target_dual_pos_patches"] / max(n_pos_slides, 1))
)
dual_quota_neg = int(
    math.ceil(DATA_CONFIG["target_dual_neg_patches"] / max(n_neg_slides, 1))
)

slide_plans = {}
for idx, row in train_df.iterrows():
    sid = row["slide_id"]
    rng_slide = np.random.default_rng(SEED + idx * 1009)
    dq = dense_quota_pos if int(row["label"]) == 1 else dense_quota_neg
    uq = dual_quota_pos if int(row["label"]) == 1 else dual_quota_neg
    if row["tumor_type"] == "micro":
        dq = int(round(dq * 1.20))
        uq = int(round(uq * 1.20))
    slide_plans[sid] = _build_slide_sampling_plan(row, dq, uq, rng_slide)

tot_dense_planned = sum(len(v[0]) for v in slide_plans.values())
tot_dual_planned = sum(len(v[1]) for v in slide_plans.values())
print(
    f"[Step 1] Planned train patch extraction: {tot_dense_planned} dense "
    f"({DATA_CONFIG['dense_target_mpp']}um/px, {DATA_CONFIG['dense_patch_size']}px) "
    f"+ {tot_dual_planned} dual-scale (20x+10x) across {len(train_df)} train slides"
)


# ==============================================================================
# 9. STREAM & EXTRACT MULTI-SCALE TRAINING PATCH BANKS + ENGINEERED FEATURES
# ==============================================================================
def _extract_patches_for_train_slide(row_dict: dict) -> dict:
    """
    Worker task: stream all planned dense & dual-scale patches for one training
    slide from S3, rasterize exact partial-safe masks, compute 32 engineered
    pathology features, and return compressed byte payloads + metadata rows.
    """
    sid = row_dict["slide_id"]
    label = int(row_dict["label"])
    cv_fold = int(row_dict["cv_fold"])
    center_id = int(row_dict["center_id"])
    ann_status = str(row_dict["annotation_status"])
    tumor_type = str(row_dict["tumor_type"])

    dense_plan, dual_plan = slide_plans[sid]
    ann = train_annotations.get(sid, {"tumor_polys": [], "exclusion_polys": []})
    t_polys = ann["tumor_polys"]
    e_polys = ann["exclusion_polys"]

    dense_records = []
    dual_records = []
    hed_samples_h = []
    hed_samples_e = []

    with S3SlideReader(
        s3_uri=row_dict["image_uri"],
        size_bytes=int(row_dict["image_size_bytes"]),
        region=DATA_CONFIG["s3_region"],
        block_size=DATA_CONFIG["block_cache_size"],
        max_blocks=DATA_CONFIG["block_cache_blocks"],
    ) as reader:
        for cx, cy, stype in dense_plan:
            rgb, bbox_l0 = reader.read_physical_patch(
                cx, cy, DATA_CONFIG["dense_patch_size"], DATA_CONFIG["dense_target_mpp"]
            )
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            tissue_cov = float(((gray < 228) & (gray > 15)).mean())
            mask = rasterize_patch_mask(
                bbox_l0, DATA_CONFIG["dense_patch_size"], t_polys, e_polys, ann_status
            )
            pos_frac = float((mask == 1).mean())
            if pos_frac == 0.0 and tissue_cov < 0.03:
                continue

            if len(hed_samples_h) < 12 and tissue_cov >= 0.15:
                hed = rgb_to_hed_od(rgb[::4, ::4])
                t_sub = (gray[::4, ::4] < 228) & (gray[::4, ::4] > 15)
                if t_sub.sum() > 20:
                    hed_samples_h.append(hed[:, :, 0][t_sub].astype(np.float32))
                    hed_samples_e.append(hed[:, :, 1][t_sub].astype(np.float32))

            dense_records.append(
                {
                    "rgb_bytes": encode_rgb_jpeg(rgb, DATA_CONFIG["jpeg_quality"]),
                    "mask_bytes": encode_mask_png(mask),
                    "meta": {
                        "slide_id": sid,
                        "cv_fold": cv_fold,
                        "center_id": center_id,
                        "slide_label": label,
                        "annotation_status": ann_status,
                        "tumor_type": tumor_type,
                        "sample_type": stype,
                        "center_x0": round(float(cx), 2),
                        "center_y0": round(float(cy), 2),
                        "pos_fraction": round(pos_frac, 5),
                        "has_tumor": int(pos_frac > 0.001),
                        "tissue_cov": round(tissue_cov, 4),
                    },
                }
            )

        for cx, cy, c_lbl, stype in dual_plan:
            rgb_20x, _ = reader.read_physical_patch(
                cx, cy, DATA_CONFIG["dual_patch_size"], DATA_CONFIG["high_target_mpp"]
            )
            gray20 = cv2.cvtColor(rgb_20x, cv2.COLOR_RGB2GRAY)
            tissue_cov20 = float(((gray20 < 228) & (gray20 > 15)).mean())
            if c_lbl == 0 and tissue_cov20 < 0.05:
                continue

            rgb_10x, _ = reader.read_physical_patch(
                cx, cy, DATA_CONFIG["dual_patch_size"], DATA_CONFIG["mid_target_mpp"]
            )
            feats_20x = extract_pathology_features(rgb_20x)

            dual_records.append(
                {
                    "rgb20_bytes": encode_rgb_jpeg(
                        rgb_20x, DATA_CONFIG["jpeg_quality"]
                    ),
                    "rgb10_bytes": encode_rgb_jpeg(
                        rgb_10x, DATA_CONFIG["jpeg_quality"]
                    ),
                    "features": feats_20x,
                    "meta": {
                        "slide_id": sid,
                        "cv_fold": cv_fold,
                        "center_id": center_id,
                        "slide_label": label,
                        "annotation_status": ann_status,
                        "tumor_type": tumor_type,
                        "sample_type": stype,
                        "center_x0": round(float(cx), 2),
                        "center_y0": round(float(cy), 2),
                        "patch_label": int(c_lbl),
                        "tissue_cov": round(tissue_cov20, 4),
                    },
                }
            )

    return {
        "slide_id": sid,
        "dense": dense_records,
        "dual": dual_records,
        "hed_h": (
            np.concatenate(hed_samples_h)
            if hed_samples_h
            else np.empty(0, dtype=np.float32)
        ),
        "hed_e": (
            np.concatenate(hed_samples_e)
            if hed_samples_e
            else np.empty(0, dtype=np.float32)
        ),
    }


DENSE_RGB_BIN = os.path.join(PATCH_BANK_DIR, "dense_rgb.bin")
DENSE_RGB_IDX = os.path.join(PATCH_BANK_DIR, "dense_rgb_idx.npy")
DENSE_MASK_BIN = os.path.join(PATCH_BANK_DIR, "dense_mask.bin")
DENSE_MASK_IDX = os.path.join(PATCH_BANK_DIR, "dense_mask_idx.npy")
DUAL_20X_BIN = os.path.join(PATCH_BANK_DIR, "dual_20x.bin")
DUAL_20X_IDX = os.path.join(PATCH_BANK_DIR, "dual_20x_idx.npy")
DUAL_10X_BIN = os.path.join(PATCH_BANK_DIR, "dual_10x.bin")
DUAL_10X_IDX = os.path.join(PATCH_BANK_DIR, "dual_10x_idx.npy")

dense_rgb_writer = IndexedBlobWriter(DENSE_RGB_BIN, DENSE_RGB_IDX)
dense_mask_writer = IndexedBlobWriter(DENSE_MASK_BIN, DENSE_MASK_IDX)
dual_20x_writer = IndexedBlobWriter(DUAL_20X_BIN, DUAL_20X_IDX)
dual_10x_writer = IndexedBlobWriter(DUAL_10X_BIN, DUAL_10X_IDX)

dense_meta_rows = []
dual_meta_rows = []
dual_features_list = []
all_hed_h = []
all_hed_e = []

t0 = time.time()
train_rows_dicts = [r.to_dict() for _, r in train_df.iterrows()]
completed_slides = 0
failed_slides = []

with ThreadPoolExecutor(max_workers=DATA_CONFIG["max_io_workers"]) as ex:
    futures = {
        ex.submit(_extract_patches_for_train_slide, rd): rd for rd in train_rows_dicts
    }
    for fut in as_completed(futures):
        rd = futures[fut]
        try:
            res = fut.result()
        except Exception as exc:
            failed_slides.append((rd, str(exc)))
            continue

        for rec in res["dense"]:
            idx_a = dense_rgb_writer.append_bytes(rec["rgb_bytes"])
            idx_b = dense_mask_writer.append_bytes(rec["mask_bytes"])
            assert idx_a == idx_b
            rec["meta"]["blob_idx"] = idx_a
            dense_meta_rows.append(rec["meta"])

        for rec in res["dual"]:
            idx_a = dual_20x_writer.append_bytes(rec["rgb20_bytes"])
            idx_b = dual_10x_writer.append_bytes(rec["rgb10_bytes"])
            assert idx_a == idx_b
            rec["meta"]["blob_idx"] = idx_a
            dual_meta_rows.append(rec["meta"])
            dual_features_list.append(rec["features"])

        if res["hed_h"].size > 0:
            all_hed_h.append(res["hed_h"])
            all_hed_e.append(res["hed_e"])

        completed_slides += 1
        if completed_slides % 54 == 0 or completed_slides == len(train_rows_dicts):
            print(
                f"[Step 1] Extracted {completed_slides}/{len(train_rows_dicts)} train slides "
                f"({len(dense_meta_rows)} dense, {len(dual_meta_rows)} dual) | {time.time() - t0:.1f}s"
            )

for rd, _ in failed_slides:
    res = _extract_patches_for_train_slide(rd)
    for rec in res["dense"]:
        idx_a = dense_rgb_writer.append_bytes(rec["rgb_bytes"])
        idx_b = dense_mask_writer.append_bytes(rec["mask_bytes"])
        rec["meta"]["blob_idx"] = idx_a
        dense_meta_rows.append(rec["meta"])
    for rec in res["dual"]:
        idx_a = dual_20x_writer.append_bytes(rec["rgb20_bytes"])
        idx_b = dual_10x_writer.append_bytes(rec["rgb10_bytes"])
        rec["meta"]["blob_idx"] = idx_a
        dual_meta_rows.append(rec["meta"])
        dual_features_list.append(rec["features"])
    if res["hed_h"].size > 0:
        all_hed_h.append(res["hed_h"])
        all_hed_e.append(res["hed_e"])

dense_rgb_writer.close()
dense_mask_writer.close()
dual_20x_writer.close()
dual_10x_writer.close()


# ==============================================================================
# 10. FIT TRAIN-ONLY STATEFUL TRANSFORMATIONS & SAVE STEP-1 ARTIFACTS
# ==============================================================================
dense_patches_df = pd.DataFrame(dense_meta_rows)
dual_patches_df = pd.DataFrame(dual_meta_rows)
dual_features_raw = np.vstack(dual_features_list).astype(np.float32)

patch_feature_scaler = StandardScaler()
dual_features_scaled = patch_feature_scaler.fit_transform(dual_features_raw).astype(
    np.float32
)

hed_h_all = (
    np.concatenate(all_hed_h) if all_hed_h else np.array([0.20, 0.45], dtype=np.float32)
)
hed_e_all = (
    np.concatenate(all_hed_e) if all_hed_e else np.array([0.18, 0.40], dtype=np.float32)
)

train_stain_h = [
    slide_metadata[s]["stain_stats"]["h_median"] for s in train_df["slide_id"]
]
train_stain_e = [
    slide_metadata[s]["stain_stats"]["e_median"] for s in train_df["slide_id"]
]

feature_stats = {
    "hed_h_mean": float(np.mean(hed_h_all)),
    "hed_h_std": float(np.std(hed_h_all) + 1e-6),
    "hed_e_mean": float(np.mean(hed_e_all)),
    "hed_e_std": float(np.std(hed_e_all) + 1e-6),
    "ref_slide_h_median": float(np.median(train_stain_h)),
    "ref_slide_e_median": float(np.median(train_stain_e)),
    "pathology_feature_names": PATHOLOGY_FEATURE_NAMES,
    "n_pathology_features": len(PATHOLOGY_FEATURE_NAMES),
}

train_df.to_csv(os.path.join(WORKING_DIR, "train_split.csv"), index=False)
val_df.to_csv(os.path.join(WORKING_DIR, "val_split.csv"), index=False)
test_df.to_csv(os.path.join(WORKING_DIR, "test_split.csv"), index=False)

dense_patches_df.to_csv(
    os.path.join(PATCH_BANK_DIR, "dense_patches_meta.csv"), index=False
)
dual_patches_df.to_csv(
    os.path.join(PATCH_BANK_DIR, "dual_patches_meta.csv"), index=False
)
np.save(os.path.join(PATCH_BANK_DIR, "dual_features_raw.npy"), dual_features_raw)
np.save(os.path.join(PATCH_BANK_DIR, "dual_features_scaled.npy"), dual_features_scaled)

with open(os.path.join(WORKING_DIR, "feature_stats.json"), "w") as f:
    json.dump(feature_stats, f, indent=2)

with open(os.path.join(WORKING_DIR, "data_config.json"), "w") as f:
    json.dump(DATA_CONFIG, f, indent=2)

with open(os.path.join(WORKING_DIR, "patch_feature_scaler.pkl"), "wb") as f:
    pickle.dump(patch_feature_scaler, f)

# Step 1 Sanity Verification
_dense_rgb_reader = IndexedBlobReader(DENSE_RGB_BIN, DENSE_RGB_IDX)
_dense_mask_reader = IndexedBlobReader(DENSE_MASK_BIN, DENSE_MASK_IDX)
_dual_20x_reader = IndexedBlobReader(DUAL_20X_BIN, DUAL_20X_IDX)

_aug = PathologyAugmenter()
_sample_rgb = _dense_rgb_reader.read_rgb(0)
_sample_mask = _dense_mask_reader.read_mask(0)
_aug_rgb, _aug_mask = _aug(_sample_rgb, mask=_sample_mask)
_sample_5ch = build_5ch_pathology_tensor(_aug_rgb, feature_stats)

assert _sample_5ch.shape == (
    5,
    DATA_CONFIG["dense_patch_size"],
    DATA_CONFIG["dense_patch_size"],
)
assert np.isfinite(_sample_5ch).all()
assert len(_dense_rgb_reader) == len(dense_patches_df)
assert len(_dual_20x_reader) == len(dual_patches_df) == dual_features_scaled.shape[0]
assert np.isfinite(dual_features_scaled).all()
assert set(dense_patches_df["slide_id"]).issubset(set(train_df["slide_id"]))
assert set(dual_patches_df["slide_id"]).issubset(set(train_df["slide_id"]))
assert set(dense_patches_df["slide_id"]).isdisjoint(set(val_df["slide_id"]))

_dense_rgb_reader.close()
_dense_mask_reader.close()
_dual_20x_reader.close()

total_disk_mb = sum(
    os.path.getsize(os.path.join(PATCH_BANK_DIR, fn))
    for fn in os.listdir(PATCH_BANK_DIR)
    if os.path.isfile(os.path.join(PATCH_BANK_DIR, fn))
) / (1024 * 1024)

print(
    f"[Step 1 Complete] Elapsed={time.time() - t_step1_start:.1f}s | "
    f"Dense Bank={len(dense_patches_df)} (pos_patches={(dense_patches_df['has_tumor']==1).sum()}) | "
    f"Dual Bank={len(dual_patches_df)} (pos={(dual_patches_df['patch_label']==1).sum()}, "
    f"neg={(dual_patches_df['patch_label']==0).sum()}) | "
    f"5ch Tensor={_sample_5ch.shape} | Patch Features={dual_features_scaled.shape} | "
    f"Bank Size={total_disk_mb:.1f} MB"
)

del all_hed_h, all_hed_e, hed_h_all, hed_e_all, dual_features_list
del _sample_rgb, _sample_mask, _aug_rgb, _aug_mask, _sample_5ch
del _dense_rgb_reader, _dense_mask_reader, _dual_20x_reader
gc.collect()


# ==============================================================================
# 11. STEP 2: MODEL CONFIGURATION & PRETRAINED PROVENANCE
# ==============================================================================
IGNORE_INDEX = int(DATA_CONFIG["ignore_index"])
N_PATHOLOGY_FEATURES = int(feature_stats["n_pathology_features"])

# Exact 50-feature contract for Stage-3 Lesion-Topology Reranker
LESION_RERANKER_FEATURES = [
    "hm_peak_prob",
    "hm_mean_prob",
    "hm_p90_prob",
    "hm_p75_prob",
    "hm_std_prob",
    "hm_integrated_mass",
    "hm_surround_contrast",
    "hm_presence_prob",
    "blob_area_um2",
    "blob_log_area_um2",
    "blob_equiv_diam_um",
    "blob_major_axis_um",
    "blob_aspect_ratio",
    "blob_solidity",
    "blob_is_micro_range",
    "subcapsular_dist_um",
    "local_hema_density",
    "slide_tissue_area_mm2",
    "ver_fused_prob",
    "ver_fused_logit",
    "ver_prob_20x",
    "ver_prob_10x",
    "ver_scale_abs_diff",
    "ver_scale_prod",
    "ver_neighborhood_max_prob",
    "ver_neighborhood_mean_prob",
    "slide_rel_prob_ratio",
    "slide_n_candidates_above_thr",
    # 12 enriched candidate-level features (sharpness, 5-pt variance, 20x morphometry, slide distances)
    "hm_peak_sharpness_5_15",
    "hm_peak_to_mean_ratio",
    "ver_neighborhood_std_prob",
    "ver_neighborhood_min_prob",
    "ver_center_vs_nb_diff",
    "morph_nuclear_area_frac",
    "morph_dark_nuclear_frac",
    "morph_nuclear_blob_mean_area",
    "morph_he_ratio_p90",
    "morph_laplacian_var_h",
    "slide_nearest_cand_dist_um",
    "slide_nearest_high_ver_dist_um",
    # 10 new topology, cross-architecture agreement, slide tumor context & relative Hema features
    "is_component_primary",
    "component_area_log_um2",
    "peak_prominence",
    "ver_arch_min_prob",
    "ver_arch_max_prob",
    "ver_arch_abs_diff",
    "slide_max_hm_prob",
    "slide_max_ver_prob",
    "slide_top3_mean_ver_prob",
    "local_hema_vs_slide_ratio",
]

MODEL_CONFIG = {
    "seed": SEED,
    "in_channels": 5,
    "ignore_index": IGNORE_INDEX,
    "n_pathology_features": N_PATHOLOGY_FEATURES,
    "pretrained_provenance": {
        "stage1_encoder": {
            "timm_name": "seresnext50_32x4d",
            "pretraining_dataset": "ImageNet-1k",
            "camelyon16_overlap": "none",
        },
        "stage1_encoder_convnext": {
            "timm_name": "convnext_small.fb_in22k_ft_in1k",
            "pretraining_dataset": "ImageNet-22k -> ImageNet-1k",
            "camelyon16_overlap": "none",
        },
        "stage2_encoder_20x": {
            "timm_name": "densenet121",
            "pretraining_dataset": "ImageNet-1k",
            "camelyon16_overlap": "none",
        },
        "stage2_encoder_10x": {
            "timm_name": "resnet34d",
            "pretraining_dataset": "ImageNet-1k",
            "camelyon16_overlap": "none",
        },
        "stage2_encoder_20x_convnext": {
            "timm_name": "convnext_tiny.fb_in22k_ft_in1k",
            "pretraining_dataset": "ImageNet-22k -> ImageNet-1k",
            "camelyon16_overlap": "none",
        },
        "stage2_encoder_10x_seresnext": {
            "timm_name": "seresnext50_32x4d",
            "pretraining_dataset": "ImageNet-1k",
            "camelyon16_overlap": "none",
        },
    },
    "stage1": {
        "backbone": "seresnext50_32x4d",
        "backbones": ["seresnext50_32x4d", "convnext_small.fb_in22k_ft_in1k"],
        "pretrained": True,
        "dropout": 0.15,
        "drop_path_rate": 0.15,
        "backbone_lr": 1.5e-4,
        "convnext_backbone_lr": 1.0e-4,
        "head_lr": 6.0e-4,
        "weight_decay": 1.5e-2,
        "ema_decay": 0.996,
        "loss_weights": {
            "focal_bce": 1.0,
            "focal_tversky": 0.85,
            "aux_deep_sup": 0.25,
            "presence": 0.25,
        },
        "tversky_alpha": 0.30,
        "tversky_beta": 0.70,
        "tversky_gamma": 1.33,
        "label_smoothing": 0.02,
    },
    "stage2": {
        "backbone_20x": "densenet121",
        "backbone_10x": "resnet34d",
        "backbone_pairs": [
            ("densenet121", "resnet34d"),
            ("convnext_tiny.fb_in22k_ft_in1k", "seresnext50_32x4d"),
        ],
        "pretrained": True,
        "embed_dim": 256,
        "num_heads": 4,
        "dropout": 0.25,
        "backbone_lr": 1.2e-4,
        "convnext_backbone_lr": 8.0e-5,
        "head_lr": 5.0e-4,
        "weight_decay": 2.0e-2,
        "ema_decay": 0.996,
        "loss_weights": {
            "primary_focal": 1.0,
            "aux_20x": 0.20,
            "aux_10x": 0.20,
            "pairwise_rank": 0.30,
        },
        "label_smoothing": 0.02,
        "rank_margin": 0.50,
    },
    "stage3_lgbm": {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "n_estimators": 600,
        "max_depth": 4,
        "num_leaves": 12,
        "min_child_samples": 15,
        "subsample": 0.80,
        "subsample_freq": 1,
        "colsample_bytree": 0.80,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "random_state": SEED,
        "n_jobs": 4,
        "verbose": -1,
    },
    "reranker_features": LESION_RERANKER_FEATURES,
}

with open(os.path.join(WORKING_DIR, "model_config.json"), "w") as _f:
    json.dump(MODEL_CONFIG, _f, indent=2)


# ==============================================================================
# 12. SHARED ARCHITECTURAL BUILDING BLOCKS & 5-CHANNEL STEM ADAPTER
# ==============================================================================
def adapt_first_conv_to_nch(
    module: nn.Module, in_chans: int = 5, extra_init_scale: float = 0.10
) -> nn.Module:
    """
    Safely adapt the first 3-channel Conv2d layer of any timm backbone to accept
    `in_chans` (5 = RGB + Hematoxylin/Eosin OD). Preserves exact pretrained RGB
    weights in channels 0..2 and initializes extra stain-OD channels cleanly.
    """
    if in_chans == 3:
        return module

    target_name = None
    target_conv = None
    for name, m in module.named_modules():
        if isinstance(m, nn.Conv2d) and m.in_channels == 3:
            target_name = name
            target_conv = m
            break

    if target_conv is None:
        raise RuntimeError(
            "Could not locate an initial 3-channel Conv2d layer to adapt."
        )

    new_conv = nn.Conv2d(
        in_channels=in_chans,
        out_channels=target_conv.out_channels,
        kernel_size=target_conv.kernel_size,
        stride=target_conv.stride,
        padding=target_conv.padding,
        dilation=target_conv.dilation,
        groups=target_conv.groups,
        bias=(target_conv.bias is not None),
        padding_mode=target_conv.padding_mode,
    )

    with torch.no_grad():
        new_conv.weight[:, :3].copy_(target_conv.weight)
        mean_w = target_conv.weight.mean(dim=1, keepdim=True)
        new_conv.weight[:, 3:].copy_(
            mean_w.repeat(1, in_chans - 3, 1, 1) * extra_init_scale
        )
        if target_conv.bias is not None:
            new_conv.bias.copy_(target_conv.bias)

    parts = target_name.split(".")
    parent = module
    for p in parts[:-1]:
        parent = (
            parent[int(p)] if isinstance(parent, nn.Sequential) else getattr(parent, p)
        )
    leaf = parts[-1]
    if isinstance(parent, nn.Sequential):
        parent[int(leaf)] = new_conv
    else:
        setattr(parent, leaf, new_conv)
    return module


def _num_groups(channels: int, max_groups: int = 16) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class ConvGNAct(nn.Module):
    """Convolution + GroupNorm + SiLU block (batch-size-1 safe for WSI inference)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        padding: int = 1,
        dilation: int = 1,
    ):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.GroupNorm(_num_groups(out_ch), out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SCSEBlock(nn.Module):
    """Concurrent Spatial and Channel Squeeze-and-Excitation (scSE) attention."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(8, channels // reduction)
        self.c_se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.s_se = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.c_se(x) + x * self.s_se(x)


class AttentionGate2d(nn.Module):
    """Additive Attention Gate filtering encoder skip features using decoder context."""

    def __init__(self, skip_ch: int, gate_ch: int, inter_ch: int):
        super().__init__()
        self.w_skip = nn.Sequential(
            nn.Conv2d(skip_ch, inter_ch, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(inter_ch), inter_ch),
        )
        self.w_gate = nn.Sequential(
            nn.Conv2d(gate_ch, inter_ch, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(inter_ch), inter_ch),
        )
        self.psi = nn.Sequential(
            nn.SiLU(inplace=True),
            nn.Conv2d(inter_ch, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, skip: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        attn = self.psi(self.w_skip(skip) + self.w_gate(gate))
        return skip * attn


class ASPPModule(nn.Module):
    """Multi-scale Atrous Spatial Pyramid Pooling bottleneck for macro/micro context."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int = 256,
        rates: Tuple[int, ...] = (1, 2, 4),
        dropout: float = 0.20,
    ):
        super().__init__()
        branch_ch = out_ch // 2
        self.b0 = ConvGNAct(in_ch, branch_ch, kernel_size=1, padding=0)
        self.dilated = nn.ModuleList(
            [
                ConvGNAct(in_ch, branch_ch, kernel_size=3, padding=r, dilation=r)
                for r in rates
            ]
        )
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, branch_ch, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(branch_ch), branch_ch),
            nn.SiLU(inplace=True),
        )
        total_ch = branch_ch * (2 + len(rates))
        self.proj = nn.Sequential(
            ConvGNAct(total_ch, out_ch, kernel_size=1, padding=0),
            nn.Dropout2d(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        feats = [self.b0(x)]
        for conv in self.dilated:
            feats.append(conv(x))
        gp = F.interpolate(
            self.global_pool(x), size=(h, w), mode="bilinear", align_corners=False
        )
        feats.append(gp)
        return self.proj(torch.cat(feats, dim=1))


class ResidualDecoderStage(nn.Module):
    """Attention-gated residual decoder block with scSE and spatial dropout."""

    def __init__(
        self,
        in_ch: int,
        skip_ch: int,
        out_ch: int,
        use_attn_gate: bool = True,
        dropout: float = 0.12,
    ):
        super().__init__()
        self.use_attn_gate = use_attn_gate
        if use_attn_gate:
            self.gate = AttentionGate2d(skip_ch, in_ch, max(32, out_ch // 2))
        self.conv1 = ConvGNAct(in_ch + skip_ch, out_ch, kernel_size=3, padding=1)
        self.conv2 = ConvGNAct(out_ch, out_ch, kernel_size=3, padding=1)
        self.shortcut = (
            nn.Conv2d(in_ch + skip_ch, out_ch, kernel_size=1, bias=False)
            if (in_ch + skip_ch) != out_ch
            else nn.Identity()
        )
        self.scse = SCSEBlock(out_ch)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x_up = F.interpolate(
            x, size=skip.shape[-2:], mode="bilinear", align_corners=False
        )
        if self.use_attn_gate:
            skip = self.gate(skip, x_up)
        cat = torch.cat([x_up, skip], dim=1)
        out = self.conv2(self.conv1(cat)) + self.shortcut(cat)
        out = self.drop(self.scse(out))
        return out


# ==============================================================================
# 13. STAGE 1 ARCHITECTURE & LOSS: STAIN-AWARE DENSE HEATMAP NETWORK
# ==============================================================================
class StainAwareDenseHeatmapNet(nn.Module):
    """
    5-channel (RGB + H&E OD) dense tumor localization network supporting both
    5-level CNN encoders (e.g. SE-ResNeXt50-32x4d) and 4-level ImageNet-22k
    ConvNeXt encoders (via a learned 5-channel stride-2 residual stem skip),
    paired with ASPP bottleneck + Attention-Gated scSE Decoder + Deep
    Supervision + LogSumExp-guided Patch Presence Head.
    """

    def __init__(
        self,
        backbone_name: str = "seresnext50_32x4d",
        pretrained: bool = True,
        in_chans: int = 5,
        dropout: float = 0.15,
        drop_path_rate: float = 0.15,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        try:
            self.encoder = timm.create_model(
                backbone_name,
                pretrained=pretrained,
                features_only=True,
                in_chans=3,
                drop_path_rate=drop_path_rate,
            )
        except TypeError:
            self.encoder = timm.create_model(
                backbone_name,
                pretrained=pretrained,
                features_only=True,
                in_chans=3,
            )
        self.encoder = adapt_first_conv_to_nch(self.encoder, in_chans=in_chans)
        enc_chs = self.encoder.feature_info.channels()

        if len(enc_chs) == 5:
            c2, c4, c8, c16, c32 = enc_chs
            self.has_stem_skip = False
            self.stem_skip = None
            self.stem_skip_res = None
        elif len(enc_chs) == 4:
            c4, c8, c16, c32 = enc_chs
            c2 = 48
            self.has_stem_skip = True
            self.stem_skip = nn.Sequential(
                nn.Conv2d(in_chans, 32, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(_num_groups(32), 32),
                nn.SiLU(inplace=True),
                ConvGNAct(32, c2, kernel_size=3, padding=1),
            )
            self.stem_skip_res = nn.Sequential(
                nn.Conv2d(in_chans, c2, kernel_size=1, stride=2, bias=False),
                nn.GroupNorm(_num_groups(c2), c2),
            )
        else:
            raise ValueError(f"Expected 4 or 5 encoder pyramid levels, got {enc_chs}")

        self.aspp = ASPPModule(c32, out_ch=256, rates=(1, 2, 4), dropout=dropout + 0.05)

        self.dec16 = ResidualDecoderStage(
            256, c16, 192, use_attn_gate=True, dropout=dropout
        )
        self.dec8 = ResidualDecoderStage(
            192, c8, 128, use_attn_gate=True, dropout=dropout * 0.75
        )
        self.dec4 = ResidualDecoderStage(
            128, c4, 64, use_attn_gate=True, dropout=dropout * 0.6
        )
        self.dec2 = ResidualDecoderStage(
            64, c2, 48, use_attn_gate=False, dropout=dropout * 0.4
        )

        self.seg_head = nn.Sequential(
            ConvGNAct(48, 32, kernel_size=3, padding=1),
            nn.Dropout2d(dropout * 0.5),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        self.aux_head_s4 = nn.Conv2d(64, 1, kernel_size=1)

        self.pres_pool_proj = nn.Sequential(
            nn.Linear(64 + 2, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout + 0.10),
            nn.Linear(64, 1),
        )
        self.lse_temp = nn.Parameter(torch.tensor(4.0))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h, w = x.shape[-2:]
        feats = self.encoder(x)
        if self.has_stem_skip:
            s4, s8, s16, s32 = feats
            s2 = F.silu(self.stem_skip(x) + self.stem_skip_res(x), inplace=True)
        else:
            s2, s4, s8, s16, s32 = feats

        b = self.aspp(s32)
        d16 = self.dec16(b, s16)
        d8 = self.dec8(d16, s8)
        d4 = self.dec4(d8, s4)
        d2 = self.dec2(d4, s2)

        d1 = F.interpolate(d2, size=(h, w), mode="bilinear", align_corners=False)
        seg_logits = self.seg_head(d1)
        aux_logits = self.aux_head_s4(d4)

        flat_aux = aux_logits.flatten(2)
        temp = self.lse_temp.clamp(1.0, 12.0)
        lse_peak = (
            torch.logsumexp(flat_aux * temp, dim=-1) - math.log(flat_aux.shape[-1])
        ) / temp
        max_peak = flat_aux.max(dim=-1).values

        spatial_w = torch.softmax(flat_aux * 2.0, dim=-1)
        d4_flat = d4.flatten(2)
        d4_attn = torch.bmm(d4_flat, spatial_w.transpose(1, 2)).squeeze(-1)

        pres_in = torch.cat([d4_attn, lse_peak, max_peak], dim=1)
        presence_logit = self.pres_pool_proj(pres_in)

        return {
            "seg_logits": seg_logits,
            "aux_logits": aux_logits,
            "presence_logit": presence_logit,
        }


class PartialSafeDenseDetectionLoss(nn.Module):
    """
    Partial-annotation-safe label-smoothed Focal BCE + recall-biased Focal
    Tversky + Stride-4 Deep Supervision + Patch Presence Loss (strictly ignoring
    pixels with value `ignore_index`).
    """

    def __init__(
        self,
        ignore_index: int = 255,
        focal_alpha: float = 0.75,
        focal_gamma: float = 2.0,
        tversky_alpha: float = 0.30,
        tversky_beta: float = 0.70,
        tversky_gamma: float = 1.33,
        label_smoothing: float = 0.02,
        w_focal_bce: float = 1.0,
        w_focal_tversky: float = 0.85,
        w_aux: float = 0.25,
        w_presence: float = 0.25,
        smooth: float = 1.0,
    ):
        super().__init__()
        self.ignore_index = int(ignore_index)
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.tversky_alpha = tversky_alpha
        self.tversky_beta = tversky_beta
        self.tversky_gamma = tversky_gamma
        self.label_smoothing = float(label_smoothing)
        self.w_focal_bce = w_focal_bce
        self.w_focal_tversky = w_focal_tversky
        self.w_aux = w_aux
        self.w_presence = w_presence
        self.smooth = smooth

    def _masked_focal_bce(
        self, logits: torch.Tensor, masks: torch.Tensor
    ) -> torch.Tensor:
        valid = (masks != self.ignore_index).unsqueeze(1).float()
        targets = (masks == 1).unsqueeze(1).float()
        targets_smooth = (
            targets * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
        )

        bce = F.binary_cross_entropy_with_logits(
            logits, targets_smooth, reduction="none"
        )
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.focal_alpha * targets + (1.0 - self.focal_alpha) * (
            1.0 - targets
        )
        focal = alpha_t * torch.pow((1.0 - pt).clamp(min=1e-6), self.focal_gamma) * bce

        denom = valid.sum().clamp(min=1.0)
        return (focal * valid).sum() / denom

    def _masked_focal_tversky(
        self, logits: torch.Tensor, masks: torch.Tensor
    ) -> torch.Tensor:
        valid = (masks != self.ignore_index).unsqueeze(1).float()
        targets = (masks == 1).unsqueeze(1).float()
        probs = torch.sigmoid(logits)

        p = probs * valid
        t = targets * valid
        tp = (p * t).sum()
        fp = (p * (1.0 - t) * valid).sum()
        fn = ((1.0 - p) * t * valid).sum()

        tversky = (tp + self.smooth) / (
            tp + self.tversky_alpha * fp + self.tversky_beta * fn + self.smooth
        )
        return torch.pow((1.0 - tversky).clamp(min=1e-6), self.tversky_gamma)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        masks: torch.Tensor,
        is_partial: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        seg_logits = outputs["seg_logits"]
        aux_logits = outputs["aux_logits"]
        pres_logit = outputs["presence_logit"]

        loss_fbce = self._masked_focal_bce(seg_logits, masks)
        loss_ftv = self._masked_focal_tversky(seg_logits, masks)

        masks_s4 = (
            F.interpolate(
                masks.unsqueeze(1).float(),
                size=aux_logits.shape[-2:],
                mode="nearest",
            )
            .squeeze(1)
            .long()
        )
        loss_aux = self._masked_focal_bce(aux_logits, masks_s4)

        has_tumor = (masks == 1).flatten(1).any(dim=1).float()
        if is_partial is None:
            is_partial = (masks == self.ignore_index).flatten(1).any(dim=1)
        else:
            is_partial = is_partial.bool()

        pres_valid = (~is_partial) | (has_tumor > 0.5)
        if pres_valid.any():
            p_logits = pres_logit.squeeze(-1)[pres_valid]
            p_targets = has_tumor[pres_valid]
            bce_p = F.binary_cross_entropy_with_logits(
                p_logits, p_targets, reduction="none"
            )
            prob_p = torch.sigmoid(p_logits)
            pt_p = prob_p * p_targets + (1.0 - prob_p) * (1.0 - p_targets)
            loss_pres = (torch.pow((1.0 - pt_p).clamp(min=1e-6), 1.5) * bce_p).mean()
        else:
            loss_pres = seg_logits.new_tensor(0.0)

        total_loss = (
            self.w_focal_bce * loss_fbce
            + self.w_focal_tversky * loss_ftv
            + self.w_aux * loss_aux
            + self.w_presence * loss_pres
        )
        components = {
            "total": float(total_loss.detach().item()),
            "focal_bce": float(loss_fbce.detach().item()),
            "focal_tversky": float(loss_ftv.detach().item()),
            "aux_s4": float(loss_aux.detach().item()),
            "presence": float(loss_pres.detach().item()),
        }
        return total_loss, components


# ==============================================================================
# 14. STAGE 2 ARCHITECTURE & LOSS: DUAL-SCALE 20x/10x CROSS-ATTENTION VERIFIER
# ==============================================================================
class SpatialAttentionPool(nn.Module):
    """Learnable spatial attention pooling over 2D feature token sequence."""

    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.attn(tokens), dim=1)
        return (tokens * w).sum(dim=1)


class CrossScaleInteractionBlock(nn.Module):
    """Bidirectional Multi-Head Cross-Attention between 20x nuclear & 10x tissue tokens."""

    def __init__(self, dim: int = 256, num_heads: int = 4, dropout: float = 0.20):
        super().__init__()
        self.norm_q20 = nn.LayerNorm(dim)
        self.norm_kv10 = nn.LayerNorm(dim)
        self.attn_20_from_10 = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.ffn20 = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

        self.norm_q10 = nn.LayerNorm(dim)
        self.norm_kv20 = nn.LayerNorm(dim)
        self.attn_10_from_20 = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.ffn10 = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self, t20: torch.Tensor, t10: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        a20, _ = self.attn_20_from_10(
            self.norm_q20(t20),
            self.norm_kv10(t10),
            self.norm_kv10(t10),
            need_weights=False,
        )
        t20_out = t20 + self.drop(a20)
        t20_out = t20_out + self.ffn20(t20_out)

        a10, _ = self.attn_10_from_20(
            self.norm_q10(t10),
            self.norm_kv20(t20),
            self.norm_kv20(t20),
            need_weights=False,
        )
        t10_out = t10 + self.drop(a10)
        t10_out = t10_out + self.ffn10(t10_out)
        return t20_out, t10_out


class DualScaleCrossAttentionVerifier(nn.Module):
    """
    Multimodal dual-scale candidate verifier:
      - 20x (0.5 um/px) 5-ch DenseNet-121 branch for nuclear chromatin & pleomorphism
      - 10x (1.0 um/px) 5-ch ResNet-34d branch for follicular/subcapsular architecture
      - Bidirectional 20x <-> 10x cross-attention interaction
      - FiLM-conditioned gating with 32 engineered H&E morphometry features
      - Auxiliary single-scale heads for regularization & Stage-3 scale-agreement features
    """

    def __init__(
        self,
        backbone_20x: str = "densenet121",
        backbone_10x: str = "resnet34d",
        pretrained: bool = True,
        in_chans: int = 5,
        n_tab_features: int = 32,
        embed_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.enc_20x = timm.create_model(
            backbone_20x,
            pretrained=pretrained,
            features_only=True,
            out_indices=(-1,),
            in_chans=3,
        )
        self.enc_20x = adapt_first_conv_to_nch(self.enc_20x, in_chans=in_chans)
        c20 = self.enc_20x.feature_info.channels()[-1]

        self.enc_10x = timm.create_model(
            backbone_10x,
            pretrained=pretrained,
            features_only=True,
            out_indices=(-1,),
            in_chans=3,
        )
        self.enc_10x = adapt_first_conv_to_nch(self.enc_10x, in_chans=in_chans)
        c10 = self.enc_10x.feature_info.channels()[-1]

        self.proj_20x = ConvGNAct(c20, embed_dim, kernel_size=1, padding=0)
        self.proj_10x = ConvGNAct(c10, embed_dim, kernel_size=1, padding=0)

        self.pos_20x = nn.Parameter(torch.randn(1, embed_dim, 7, 7) * 0.02)
        self.pos_10x = nn.Parameter(torch.randn(1, embed_dim, 7, 7) * 0.02)

        self.cross_block = CrossScaleInteractionBlock(
            dim=embed_dim, num_heads=num_heads, dropout=dropout * 0.8
        )
        self.pool_20x = SpatialAttentionPool(embed_dim, dropout=dropout * 0.6)
        self.pool_10x = SpatialAttentionPool(embed_dim, dropout=dropout * 0.6)

        self.aux_head_20x = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, 1),
        )
        self.aux_head_10x = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, 1),
        )

        self.vis_fusion = nn.Sequential(
            nn.Linear(embed_dim * 4, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
        )

        tab_dim = 128
        self.tab_in = nn.Sequential(
            nn.Linear(n_tab_features, tab_dim),
            nn.LayerNorm(tab_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout * 0.8),
        )
        self.tab_res = nn.Sequential(
            nn.Linear(tab_dim, tab_dim),
            nn.LayerNorm(tab_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout * 0.8),
            nn.Linear(tab_dim, tab_dim),
        )
        self.tab_norm = nn.LayerNorm(tab_dim)
        self.film_gen = nn.Linear(tab_dim, embed_dim * 2)

        self.final_proj = nn.Sequential(
            nn.Linear(embed_dim + tab_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(128, 1)

    @staticmethod
    def _add_pos(feat: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        if feat.shape[-2:] != pos.shape[-2:]:
            pos = F.interpolate(
                pos, size=feat.shape[-2:], mode="bilinear", align_corners=False
            )
        return feat + pos

    def forward(
        self,
        x_20x: torch.Tensor,
        x_10x: torch.Tensor,
        tab_feats: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        f20 = self.proj_20x(self.enc_20x(x_20x)[-1])
        f10 = self.proj_10x(self.enc_10x(x_10x)[-1])

        t20 = self._add_pos(f20, self.pos_20x).flatten(2).transpose(1, 2)
        t10 = self._add_pos(f10, self.pos_10x).flatten(2).transpose(1, 2)

        t20_ctx, t10_ctx = self.cross_block(t20, t10)
        v20 = self.pool_20x(t20_ctx)
        v10 = self.pool_10x(t10_ctx)

        logit_20x = self.aux_head_20x(v20)
        logit_10x = self.aux_head_10x(v10)

        vis_cat = torch.cat([v20, v10, v20 * v10, torch.abs(v20 - v10)], dim=1)
        v_vis = self.vis_fusion(vis_cat)

        h_tab = self.tab_in(tab_feats)
        v_tab = self.tab_norm(h_tab + self.tab_res(h_tab))

        gamma, beta = self.film_gen(v_tab).chunk(2, dim=1)
        v_vis_mod = v_vis * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta

        emb = self.final_proj(torch.cat([v_vis_mod, v_tab], dim=1))
        logit = self.classifier(emb)

        return {
            "logit": logit,
            "logit_20x": logit_20x,
            "logit_10x": logit_10x,
            "embedding": emb,
        }


class DualScaleVerifierLoss(nn.Module):
    """
    Label-smoothed Focal BCE on fused + 20x + 10x heads plus FROC-aligned
    smooth Pairwise Margin Ranking Loss.
    """

    def __init__(
        self,
        focal_gamma: float = 1.5,
        pos_weight: float = 1.15,
        label_smoothing: float = 0.02,
        w_primary: float = 1.0,
        w_aux_20x: float = 0.20,
        w_aux_10x: float = 0.20,
        w_rank: float = 0.30,
        rank_margin: float = 0.50,
        rank_beta: float = 2.0,
    ):
        super().__init__()
        self.focal_gamma = focal_gamma
        self.pos_weight = pos_weight
        self.label_smoothing = label_smoothing
        self.w_primary = w_primary
        self.w_aux_20x = w_aux_20x
        self.w_aux_10x = w_aux_10x
        self.w_rank = w_rank
        self.rank_margin = rank_margin
        self.rank_beta = rank_beta

    def _smoothed_focal_bce(
        self, logits: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        logits_1d = logits.view(-1)
        y = labels.float().view(-1)
        y_smooth = y * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing

        bce = F.binary_cross_entropy_with_logits(logits_1d, y_smooth, reduction="none")
        probs = torch.sigmoid(logits_1d)
        pt = probs * y + (1.0 - probs) * (1.0 - y)
        cls_w = torch.where(
            y > 0.5, logits_1d.new_tensor(self.pos_weight), logits_1d.new_tensor(1.0)
        )
        return (
            cls_w * torch.pow((1.0 - pt).clamp(min=1e-6), self.focal_gamma) * bce
        ).mean()

    def _pairwise_rank_loss(
        self, logits: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        logits_1d = logits.view(-1)
        y = labels.view(-1)
        pos_logits = logits_1d[y > 0.5]
        neg_logits = logits_1d[y <= 0.5]
        if pos_logits.numel() == 0 or neg_logits.numel() == 0:
            return logits_1d.new_tensor(0.0)
        diff = pos_logits.unsqueeze(1) - neg_logits.unsqueeze(0)
        return (
            F.softplus(-self.rank_beta * (diff - self.rank_margin)).mean()
            / self.rank_beta
        )

    def forward(
        self, outputs: Dict[str, torch.Tensor], labels: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss_main = self._smoothed_focal_bce(outputs["logit"], labels)
        loss_20 = self._smoothed_focal_bce(outputs["logit_20x"], labels)
        loss_10 = self._smoothed_focal_bce(outputs["logit_10x"], labels)
        loss_rank = self._pairwise_rank_loss(outputs["logit"], labels)

        total = (
            self.w_primary * loss_main
            + self.w_aux_20x * loss_20
            + self.w_aux_10x * loss_10
            + self.w_rank * loss_rank
        )
        return total, {
            "total": float(total.detach().item()),
            "primary": float(loss_main.detach().item()),
            "aux_20x": float(loss_20.detach().item()),
            "aux_10x": float(loss_10.detach().item()),
            "rank": float(loss_rank.detach().item()),
        }


# ==============================================================================
# 15. STAGE 3 MODEL: LESION-TOPOLOGY BLENDED GBDT + LOGISTIC RERANKER
# ==============================================================================
class _FoldBlendedReranker:
    """Per-fold probability blend of LightGBM + HistGradientBoosting + L2 Logistic."""

    def __init__(
        self,
        lgb_clf: lgb.LGBMClassifier,
        hgb_clf: HistGradientBoostingClassifier,
        lr_pipe: Pipeline,
        weights: Tuple[float, float, float] = (0.55, 0.25, 0.20),
    ):
        self.lgb_clf = lgb_clf
        self.hgb_clf = hgb_clf
        self.lr_pipe = lr_pipe
        self.weights = weights

    def predict_proba(self, X_df: pd.DataFrame) -> np.ndarray:
        X_np = X_df.to_numpy(dtype=np.float32)
        p_lgb = self.lgb_clf.predict_proba(X_df)[:, 1]
        p_hgb = self.hgb_clf.predict_proba(X_np)[:, 1]
        p_lr = self.lr_pipe.predict_proba(X_np)[:, 1]
        w_lgb, w_hgb, w_lr = self.weights
        p1 = np.clip(w_lgb * p_lgb + w_hgb * p_hgb + w_lr * p_lr, 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - p1, p1]).astype(np.float32)


class LesionTopologyGBDTReranker:
    """
    Lesion-level candidate reranker combining Stage-1 heatmap blob topology,
    Stage-2 dual-scale (20x/10x) cellular scores, 20x nuclear/H&E morphometry,
    subcapsular geometry, and slide-relative context via a per-fold LightGBM +
    HistGradientBoosting + standardized Logistic probability blend.
    """

    def __init__(
        self,
        feature_names: Optional[List[str]] = None,
        lgbm_params: Optional[dict] = None,
    ):
        self.feature_names = list(feature_names or LESION_RERANKER_FEATURES)
        self.lgbm_params = copy.deepcopy(lgbm_params or MODEL_CONFIG["stage3_lgbm"])
        self.models: List[_FoldBlendedReranker] = []
        self.is_fitted: bool = False

    def _prepare_matrix(self, X) -> pd.DataFrame:
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        assert arr.shape[1] == len(
            self.feature_names
        ), f"Expected {len(self.feature_names)} reranker features, got {arr.shape[1]}"
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return pd.DataFrame(arr, columns=self.feature_names)

    def fit_fold(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        sample_weight: Optional[np.ndarray] = None,
        early_stopping_rounds: int = 40,
        fold_seed_offset: int = 0,
    ) -> _FoldBlendedReranker:
        X_tr = self._prepare_matrix(X_train)
        X_tr_np = X_tr.to_numpy(dtype=np.float32)
        y_tr = np.asarray(y_train, dtype=np.int32)

        fold_seed = int(self.lgbm_params.get("random_state", SEED)) + int(
            fold_seed_offset
        )
        params = copy.deepcopy(self.lgbm_params)
        params["random_state"] = fold_seed
        n_pos = int((y_tr == 1).sum())
        n_neg = int((y_tr == 0).sum())
        pos_w = (
            float(min(max(n_neg / max(n_pos, 1), 0.5), 12.0))
            if (n_pos > 0 and n_neg > 0)
            else 1.0
        )
        if n_pos > 0 and n_neg > 0:
            params["scale_pos_weight"] = pos_w

        lgb_clf = lgb.LGBMClassifier(**params)
        if X_val is not None and y_val is not None and len(np.unique(y_val)) > 1:
            X_va = self._prepare_matrix(X_val)
            y_va = np.asarray(y_val, dtype=np.int32)
            lgb_clf.fit(
                X_tr,
                y_tr,
                sample_weight=sample_weight,
                eval_set=[(X_va, y_va)],
                callbacks=[
                    lgb.early_stopping(
                        stopping_rounds=early_stopping_rounds, verbose=False
                    )
                ],
            )
        else:
            lgb_clf.fit(X_tr, y_tr, sample_weight=sample_weight)

        bal_w = np.where(y_tr == 1, pos_w, 1.0).astype(np.float32)
        if sample_weight is not None:
            eff_sw = np.asarray(sample_weight, dtype=np.float32) * bal_w
        else:
            eff_sw = bal_w

        hgb_clf = HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.03,
            max_depth=4,
            max_leaf_nodes=12,
            min_samples_leaf=15,
            l2_regularization=5.0,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=25,
            random_state=fold_seed,
        )
        hgb_clf.fit(X_tr_np, y_tr, sample_weight=eff_sw)

        lr_pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "lr",
                    LogisticRegression(
                        C=0.25,
                        penalty="l2",
                        max_iter=1000,
                        random_state=fold_seed,
                    ),
                ),
            ]
        )
        lr_pipe.fit(X_tr_np, y_tr, lr__sample_weight=eff_sw)

        blended = _FoldBlendedReranker(
            lgb_clf=lgb_clf,
            hgb_clf=hgb_clf,
            lr_pipe=lr_pipe,
            weights=(0.55, 0.25, 0.20),
        )
        self.models.append(blended)
        self.is_fitted = True
        return blended

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert (
            self.is_fitted and len(self.models) > 0
        ), "Reranker must be fitted before inference."
        X_df = self._prepare_matrix(X)
        if len(X_df) == 0:
            return np.empty(0, dtype=np.float32)
        preds = np.mean([m.predict_proba(X_df)[:, 1] for m in self.models], axis=0)
        return np.clip(preds, 1e-6, 1.0 - 1e-6).astype(np.float32)

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "feature_names": self.feature_names,
                    "lgbm_params": self.lgbm_params,
                    "models": self.models,
                    "is_fitted": self.is_fitted,
                },
                f,
            )

    @classmethod
    def load(cls, path: str) -> "LesionTopologyGBDTReranker":
        with open(path, "rb") as f:
            payload = pickle.load(f)
        obj = cls(
            feature_names=payload["feature_names"],
            lgbm_params=payload["lgbm_params"],
        )
        obj.models = payload["models"]
        obj.is_fitted = payload["is_fitted"]
        return obj


# ==============================================================================
# 16. OPTIMIZER, WARMUP-COSINE SCHEDULER, EMA & MODEL FACTORIES
# ==============================================================================
def build_differential_adamw(
    model: nn.Module,
    backbone_prefixes: Tuple[str, ...],
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
) -> AdamW:
    no_decay_keywords = ("bias", "norm", "bn", "gn", "pos_", "lse_temp", "gamma")
    groups = {
        "backbone_decay": [],
        "backbone_no_decay": [],
        "head_decay": [],
        "head_no_decay": [],
    }

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_backbone = any(name.startswith(pref) for pref in backbone_prefixes)
        is_no_decay = (param.ndim <= 1) or any(
            k in name.lower() for k in no_decay_keywords
        )
        if is_backbone and not is_no_decay:
            groups["backbone_decay"].append(param)
        elif is_backbone and is_no_decay:
            groups["backbone_no_decay"].append(param)
        elif not is_backbone and not is_no_decay:
            groups["head_decay"].append(param)
        else:
            groups["head_no_decay"].append(param)

    param_groups = []
    if groups["backbone_decay"]:
        param_groups.append(
            {
                "params": groups["backbone_decay"],
                "lr": backbone_lr,
                "weight_decay": weight_decay,
            }
        )
    if groups["backbone_no_decay"]:
        param_groups.append(
            {
                "params": groups["backbone_no_decay"],
                "lr": backbone_lr,
                "weight_decay": 0.0,
            }
        )
    if groups["head_decay"]:
        param_groups.append(
            {
                "params": groups["head_decay"],
                "lr": head_lr,
                "weight_decay": weight_decay,
            }
        )
    if groups["head_no_decay"]:
        param_groups.append(
            {"params": groups["head_no_decay"], "lr": head_lr, "weight_decay": 0.0}
        )

    return AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float = 0.08,
    min_lr_ratio: float = 0.02,
) -> LambdaLR:
    total_steps = max(1, int(total_steps))
    warmup_steps = max(1, int(round(total_steps * warmup_ratio)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda)


class ModelEMA:
    """Exponential Moving Average of model weights for cross-center generalization."""

    def __init__(self, model: nn.Module, decay: float = 0.996):
        self.decay = float(decay)
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(src, alpha=1.0 - self.decay)
            else:
                v.copy_(src)


def build_stage1_components(
    pretrained: bool = True,
    device: torch.device = DEVICE,
    backbone_name: Optional[str] = None,
) -> Tuple[nn.Module, nn.Module, AdamW]:
    cfg = MODEL_CONFIG["stage1"]
    b_name = backbone_name or cfg["backbone"]
    model = StainAwareDenseHeatmapNet(
        backbone_name=b_name,
        pretrained=pretrained,
        in_chans=MODEL_CONFIG["in_channels"],
        dropout=cfg["dropout"],
        drop_path_rate=cfg.get("drop_path_rate", 0.15),
    ).to(device)

    lw = cfg["loss_weights"]
    criterion = PartialSafeDenseDetectionLoss(
        ignore_index=MODEL_CONFIG["ignore_index"],
        tversky_alpha=cfg["tversky_alpha"],
        tversky_beta=cfg["tversky_beta"],
        tversky_gamma=cfg["tversky_gamma"],
        label_smoothing=cfg.get("label_smoothing", 0.02),
        w_focal_bce=lw["focal_bce"],
        w_focal_tversky=lw["focal_tversky"],
        w_aux=lw["aux_deep_sup"],
        w_presence=lw["presence"],
    ).to(device)

    bb_lr = (
        cfg.get("convnext_backbone_lr", cfg["backbone_lr"])
        if "convnext" in b_name.lower()
        else cfg["backbone_lr"]
    )
    optimizer = build_differential_adamw(
        model=model,
        backbone_prefixes=("encoder.",),
        backbone_lr=bb_lr,
        head_lr=cfg["head_lr"],
        weight_decay=cfg["weight_decay"],
    )
    return model, criterion, optimizer


def build_stage2_components(
    pretrained: bool = True,
    device: torch.device = DEVICE,
    backbone_20x: Optional[str] = None,
    backbone_10x: Optional[str] = None,
) -> Tuple[nn.Module, nn.Module, AdamW]:
    cfg = MODEL_CONFIG["stage2"]
    b20 = backbone_20x or cfg["backbone_20x"]
    b10 = backbone_10x or cfg["backbone_10x"]
    model = DualScaleCrossAttentionVerifier(
        backbone_20x=b20,
        backbone_10x=b10,
        pretrained=pretrained,
        in_chans=MODEL_CONFIG["in_channels"],
        n_tab_features=MODEL_CONFIG["n_pathology_features"],
        embed_dim=cfg["embed_dim"],
        num_heads=cfg["num_heads"],
        dropout=cfg["dropout"],
    ).to(device)

    lw = cfg["loss_weights"]
    criterion = DualScaleVerifierLoss(
        label_smoothing=cfg["label_smoothing"],
        w_primary=lw["primary_focal"],
        w_aux_20x=lw["aux_20x"],
        w_aux_10x=lw["aux_10x"],
        w_rank=lw["pairwise_rank"],
        rank_margin=cfg["rank_margin"],
    ).to(device)

    bb_lr = (
        cfg.get("convnext_backbone_lr", cfg["backbone_lr"])
        if ("convnext" in b20.lower() or "convnext" in b10.lower())
        else cfg["backbone_lr"]
    )
    optimizer = build_differential_adamw(
        model=model,
        backbone_prefixes=("enc_20x.", "enc_10x."),
        backbone_lr=bb_lr,
        head_lr=cfg["head_lr"],
        weight_decay=cfg["weight_decay"],
    )
    return model, criterion, optimizer


def build_stage3_reranker() -> LesionTopologyGBDTReranker:
    return LesionTopologyGBDTReranker(
        feature_names=MODEL_CONFIG["reranker_features"],
        lgbm_params=MODEL_CONFIG["stage3_lgbm"],
    )


# Instantiate primary Stage 1, Stage 2, and Stage 3 objects and verify dry-run shapes
stage1_model, stage1_criterion, stage1_optimizer = build_stage1_components(
    pretrained=MODEL_CONFIG["stage1"]["pretrained"], device=DEVICE
)
stage2_model, stage2_criterion, stage2_optimizer = build_stage2_components(
    pretrained=MODEL_CONFIG["stage2"]["pretrained"], device=DEVICE
)
stage3_reranker = build_stage3_reranker()

_dps = int(DATA_CONFIG["dense_patch_size"])
stage1_model.eval()
stage2_model.eval()
with torch.no_grad():
    _x_dense = torch.randn(2, 5, _dps, _dps, device=DEVICE)
    _mask_dense = torch.zeros(2, _dps, _dps, dtype=torch.long, device=DEVICE)
    _mask_dense[0, 64:112, 64:112] = 1
    _mask_dense[1, :, :] = IGNORE_INDEX
    _out1 = stage1_model(_x_dense)
    _loss1, _comp1 = stage1_criterion(_out1, _mask_dense)
    assert _out1["seg_logits"].shape == (2, 1, _dps, _dps)
    assert _out1["aux_logits"].shape == (2, 1, _dps // 4, _dps // 4)
    assert _out1["presence_logit"].shape == (2, 1)
    assert torch.isfinite(_loss1)

    _convnext_chk = StainAwareDenseHeatmapNet(
        backbone_name=MODEL_CONFIG["stage1"]["backbones"][1],
        pretrained=False,
        in_chans=MODEL_CONFIG["in_channels"],
        dropout=MODEL_CONFIG["stage1"]["dropout"],
        drop_path_rate=MODEL_CONFIG["stage1"]["drop_path_rate"],
    ).to(DEVICE)
    _convnext_chk.eval()
    _out1_cn = _convnext_chk(_x_dense)
    assert _out1_cn["seg_logits"].shape == (2, 1, _dps, _dps)
    assert _out1_cn["aux_logits"].shape == (2, 1, _dps // 4, _dps // 4)
    assert _out1_cn["presence_logit"].shape == (2, 1)
    _s1_cn_params = sum(p.numel() for p in _convnext_chk.parameters()) / 1e6
    del _convnext_chk, _out1_cn

    _x20 = torch.randn(2, 5, 224, 224, device=DEVICE)
    _x10 = torch.randn(2, 5, 224, 224, device=DEVICE)
    _tab = torch.randn(2, N_PATHOLOGY_FEATURES, device=DEVICE)
    _y2 = torch.tensor([1, 0], dtype=torch.long, device=DEVICE)
    _out2 = stage2_model(_x20, _x10, _tab)
    _loss2, _comp2 = stage2_criterion(_out2, _y2)
    assert _out2["logit"].shape == (2, 1)
    assert _out2["embedding"].shape == (2, 128)
    assert torch.isfinite(_loss2)

    _s2_pair2 = MODEL_CONFIG["stage2"]["backbone_pairs"][1]
    _s2_cn_chk = DualScaleCrossAttentionVerifier(
        backbone_20x=_s2_pair2[0],
        backbone_10x=_s2_pair2[1],
        pretrained=False,
        in_chans=MODEL_CONFIG["in_channels"],
        n_tab_features=MODEL_CONFIG["n_pathology_features"],
        embed_dim=MODEL_CONFIG["stage2"]["embed_dim"],
        num_heads=MODEL_CONFIG["stage2"]["num_heads"],
        dropout=MODEL_CONFIG["stage2"]["dropout"],
    ).to(DEVICE)
    _s2_cn_chk.eval()
    _out2_cn = _s2_cn_chk(_x20, _x10, _tab)
    assert _out2_cn["logit"].shape == (2, 1)
    assert _out2_cn["embedding"].shape == (2, 128)
    _s2_cn_params = sum(p.numel() for p in _s2_cn_chk.parameters()) / 1e6
    del _s2_cn_chk, _out2_cn

_s1_params = sum(p.numel() for p in stage1_model.parameters()) / 1e6
_s2_params = sum(p.numel() for p in stage2_model.parameters()) / 1e6
print(
    f"[Step 2 Complete] Device={DEVICE} | "
    f"Stage1 StainAwareDenseHeatmapNet ({MODEL_CONFIG['stage1']['backbone']}: {_s1_params:.2f}M, "
    f"{MODEL_CONFIG['stage1']['backbones'][1]}: {_s1_cn_params:.2f}M) | "
    f"Stage2 DualScaleCrossAttentionVerifier ({MODEL_CONFIG['stage2']['backbone_20x']}+"
    f"{MODEL_CONFIG['stage2']['backbone_10x']}: {_s2_params:.2f}M, "
    f"{_s2_pair2[0]}+{_s2_pair2[1]}: {_s2_cn_params:.2f}M) | "
    f"Stage3 LesionTopologyGBDTReranker: {len(LESION_RERANKER_FEATURES)} features | "
    f"Dry-run losses: s1={_comp1['total']:.4f}, s2={_comp2['total']:.4f}"
)

del _x_dense, _mask_dense, _out1, _loss1, _x20, _x10, _tab, _y2, _out2, _loss2
if torch.cuda.is_available():
    torch.cuda.empty_cache()
gc.collect()


# ==============================================================================
# 17. STEP 3: TRAINING & INFERENCE CONFIGURATION + DATASETS
# ==============================================================================
t_step3_start = time.time()

TRAIN_CONFIG = {
    "oof_folds": [0, 1],
    "stage1_backbones": list(MODEL_CONFIG["stage1"]["backbones"]),
    "stage2_backbone_pairs": list(MODEL_CONFIG["stage2"]["backbone_pairs"]),
    "stage1_epochs": 10,
    "stage1_batch_size": 24,
    "stage1_patience": 3,
    "stage1_cutmix_prob": 0.40,
    "stage2_epochs": 10,
    "stage2_batch_size": 32,
    "stage2_patience": 3,
    "hard_neg_target_total": 1800,
    "hard_neg_max_per_slide": 28,
    "hard_neg_tumor_buffer_um": 150.0,
    "num_workers": 4,
    "grad_clip": 2.0,
    "tab_noise_std": 0.08,
    "tab_noise_prob": 0.50,
    "reranker_n_folds": 5,
}

INFER_CONFIG = {
    "hm_mpp": 5.0,
    "dense_stride_px": 256,  # 320px tile - 64px overlap = 256px stride
    "min_tile_tissue_frac": 0.010,
    "supertile_grid": 6,
    "max_supertile_px": 3072,
    "stage1_batch_size": 48,
    "stage2_batch_size": 48,
    "seed_prob_thr": 0.05,
    "backup_prob_thr": 0.02,
    "peak_footprint_um": 100.0,
    "min_peak_dist_um": 75.0,
    "subpeak_min_comp_diam_um": 400.0,
    "subpeak_min_dist_um": 260.0,
    "max_subpeaks_per_comp": 6,
    "min_blob_area_px": 4,
    "max_candidates_per_slide": 64,
    "dual_probe_offset_um": 24.0,
    "slide_workers": 16,
    "nms_radius_um": 110.0,
    "same_comp_nms_radius_um": 1000.0,
    "valley_ratio_thr": 0.60,
    "min_final_conf": 0.005,
    "max_dets_per_slide": 40,
}

SCORER_PATH = "/data/estrauss-ldap/camelyon16-v2/scripts/score_validation.py"
VAL_PRED_PATH = os.path.join(WORKING_DIR, "validation_predictions.csv")
VAL_SCORE_PATH = os.path.join(WORKING_DIR, "validation_score.json")
SUBMISSION_PATH = os.path.join(SUBMISSION_DIR, "submission_203f909b72584c76adfd993605e060b5.csv")


def make_autocast():
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=DEVICE.type, enabled=USE_AMP)
    return torch.cuda.amp.autocast(enabled=USE_AMP)


def make_grad_scaler():
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler(DEVICE.type, enabled=USE_AMP)
    return torch.cuda.amp.GradScaler(enabled=USE_AMP)


class DenseHeatmapDataset(Dataset):
    """5-channel (RGB + H&E OD) dense segmentation dataset over Step 1 patch bank."""

    def __init__(self, meta_df: pd.DataFrame, is_train: bool = True):
        self.blob_indices = meta_df["blob_idx"].to_numpy(dtype=np.int64)
        self.is_partial = (meta_df["annotation_status"] == "partial").to_numpy(
            dtype=np.bool_
        )
        self.is_train = is_train
        self.rgb_reader = IndexedBlobReader(DENSE_RGB_BIN, DENSE_RGB_IDX)
        self.mask_reader = IndexedBlobReader(DENSE_MASK_BIN, DENSE_MASK_IDX)
        self.augmenter = (
            PathologyAugmenter(p_stain=0.80, p_blur=0.20) if is_train else None
        )

    def __len__(self) -> int:
        return int(len(self.blob_indices))

    def __getitem__(self, idx: int):
        b_idx = int(self.blob_indices[idx])
        rgb = self.rgb_reader.read_rgb(b_idx)
        mask = self.mask_reader.read_mask(b_idx)
        if self.augmenter is not None:
            rgb, mask = self.augmenter(rgb, mask=mask)
        x_5ch = build_5ch_pathology_tensor(rgb, feature_stats)
        return (
            torch.from_numpy(x_5ch),
            torch.from_numpy(mask.astype(np.int64)),
            torch.tensor(bool(self.is_partial[idx]), dtype=torch.bool),
        )


class DualScaleVerifierDataset(Dataset):
    """
    Concentric 20x/10x 5-channel + 32 H&E morphometry dataset over Step 1 patch bank
    plus optional fold-isolated Stage-1 mined hard-negative patch bank.
    """

    def __init__(
        self,
        meta_df: pd.DataFrame,
        scaled_features: np.ndarray,
        is_train: bool = True,
        extra_scaled_features: Optional[np.ndarray] = None,
        extra_20x_paths: Optional[Tuple[str, str]] = None,
        extra_10x_paths: Optional[Tuple[str, str]] = None,
    ):
        self.blob_indices = meta_df["blob_idx"].to_numpy(dtype=np.int64)
        self.orig_rows = meta_df["orig_row"].to_numpy(dtype=np.int64)
        self.labels = meta_df["patch_label"].to_numpy(dtype=np.int64)
        self.source_bank = (
            meta_df["source_bank"].to_numpy(dtype=np.int64)
            if "source_bank" in meta_df.columns
            else np.zeros(len(meta_df), dtype=np.int64)
        )
        self.scaled_features = scaled_features
        self.extra_scaled_features = extra_scaled_features
        self.is_train = is_train
        self.reader_20x = IndexedBlobReader(DUAL_20X_BIN, DUAL_20X_IDX)
        self.reader_10x = IndexedBlobReader(DUAL_10X_BIN, DUAL_10X_IDX)
        self.extra_reader_20x = (
            IndexedBlobReader(extra_20x_paths[0], extra_20x_paths[1])
            if extra_20x_paths is not None
            else None
        )
        self.extra_reader_10x = (
            IndexedBlobReader(extra_10x_paths[0], extra_10x_paths[1])
            if extra_10x_paths is not None
            else None
        )
        self.augmenter = (
            PathologyAugmenter(p_stain=0.80, p_blur=0.20) if is_train else None
        )

    def __len__(self) -> int:
        return int(len(self.blob_indices))

    def __getitem__(self, idx: int):
        b_idx = int(self.blob_indices[idx])
        src = int(self.source_bank[idx])
        if src == 1 and self.extra_reader_20x is not None:
            rgb20 = self.extra_reader_20x.read_rgb(b_idx)
            rgb10 = self.extra_reader_10x.read_rgb(b_idx)
            tab = self.extra_scaled_features[int(self.orig_rows[idx])].copy()
        else:
            rgb20 = self.reader_20x.read_rgb(b_idx)
            rgb10 = self.reader_10x.read_rgb(b_idx)
            tab = self.scaled_features[int(self.orig_rows[idx])].copy()

        if self.augmenter is not None:
            rgb20, rgb10 = self.augmenter(rgb20, paired_rgb=rgb10)
        x20 = build_5ch_pathology_tensor(rgb20, feature_stats)
        x10 = build_5ch_pathology_tensor(rgb10, feature_stats)
        if self.is_train and random.random() < TRAIN_CONFIG["tab_noise_prob"]:
            tab = tab + np.random.normal(
                0.0, TRAIN_CONFIG["tab_noise_std"], size=tab.shape
            ).astype(np.float32)
        return (
            torch.from_numpy(x20),
            torch.from_numpy(x10),
            torch.from_numpy(tab),
            torch.tensor(int(self.labels[idx]), dtype=torch.long),
        )


def build_dense_sampler(df_sub: pd.DataFrame) -> WeightedRandomSampler:
    has_t = df_sub["has_tumor"].to_numpy(dtype=np.int64)
    stypes = df_sub["sample_type"].astype(str).to_numpy()
    n_pos = max(int((has_t == 1).sum()), 1)
    n_neg = max(int((has_t == 0).sum()), 1)

    weights = np.where(has_t == 1, 1.0 / n_pos, 1.0 / n_neg).astype(np.float64)
    for i, st in enumerate(stypes):
        if "micro" in st:
            weights[i] *= 1.50
        elif "boundary" in st:
            weights[i] *= 1.25
        elif "high_hema" in st or "safe_neg" in st:
            weights[i] *= 1.25
    weights /= weights.sum()
    return WeightedRandomSampler(
        weights=torch.from_numpy(weights),
        num_samples=len(df_sub),
        replacement=True,
    )


def build_dual_sampler(df_sub: pd.DataFrame) -> WeightedRandomSampler:
    lbls = df_sub["patch_label"].to_numpy(dtype=np.int64)
    stypes = df_sub["sample_type"].astype(str).to_numpy()
    n_pos = max(int((lbls == 1).sum()), 1)
    n_neg = max(int((lbls == 0).sum()), 1)

    weights = np.where(lbls == 1, 1.0 / n_pos, 1.0 / n_neg).astype(np.float64)
    for i, st in enumerate(stypes):
        if "micro" in st:
            weights[i] *= 1.60
        elif "mined_stage1_fp" in st:
            weights[i] *= 1.55
        elif "high_hema" in st or "peritumoral" in st:
            weights[i] *= 1.35
    weights /= weights.sum()
    return WeightedRandomSampler(
        weights=torch.from_numpy(weights),
        num_samples=len(df_sub),
        replacement=True,
    )


dual_patches_work_df = dual_patches_df.copy()
dual_patches_work_df["orig_row"] = np.arange(len(dual_patches_work_df), dtype=np.int64)
dual_patches_work_df["source_bank"] = 0


# ==============================================================================
# 18. STAGE 1 & STAGE 2 FOLD TRAINING + TEMPERATURE CALIBRATION
# ==============================================================================
@torch.no_grad()
def evaluate_stage1(model: nn.Module, loader: DataLoader, criterion: nn.Module) -> dict:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    tp_soft = 0.0
    fp_soft = 0.0
    fn_soft = 0.0
    pres_probs = []
    pres_targets = []

    for x, mask, is_part in loader:
        x = x.to(DEVICE, non_blocking=True)
        mask = mask.to(DEVICE, non_blocking=True)
        is_part = is_part.to(DEVICE, non_blocking=True)

        with make_autocast():
            out = model(x)
            loss, _ = criterion(out, mask, is_partial=is_part)

        total_loss += float(loss.item())
        n_batches += 1

        valid = (mask != IGNORE_INDEX).unsqueeze(1).float()
        target = (mask == 1).unsqueeze(1).float()
        prob = torch.sigmoid(out["seg_logits"].float())
        tp_soft += float((prob * target * valid).sum().item())
        fp_soft += float((prob * (1.0 - target) * valid).sum().item())
        fn_soft += float(((1.0 - prob) * target * valid).sum().item())

        has_t = (mask == 1).flatten(1).any(dim=1)
        rel = (~is_part) | has_t
        if rel.any():
            pres_probs.append(
                torch.sigmoid(out["presence_logit"].float().squeeze(-1)[rel])
                .cpu()
                .numpy()
            )
            pres_targets.append(has_t[rel].long().cpu().numpy())

    soft_dice = (2.0 * tp_soft + 1.0) / (2.0 * tp_soft + fp_soft + fn_soft + 1.0)
    if pres_probs:
        yp = np.concatenate(pres_probs)
        yt = np.concatenate(pres_targets)
        pres_auc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else 0.5
    else:
        pres_auc = 0.5

    sel_score = 0.55 * soft_dice + 0.45 * pres_auc
    return {
        "loss": total_loss / max(n_batches, 1),
        "soft_dice": soft_dice,
        "pres_auc": pres_auc,
        "score": sel_score,
    }


def _apply_safe_cutmix_dense(
    x: torch.Tensor, mask: torch.Tensor, is_part: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply CutMix regularization strictly among complete/negative patches."""
    elig = torch.where(~is_part)[0]
    if elig.numel() < 2:
        return x, mask
    perm = elig[torch.randperm(elig.numel(), device=x.device)]
    _, _, h, w = x.shape
    lam = float(np.random.beta(1.0, 1.0))
    cut_rat = math.sqrt(max(0.08, 1.0 - lam))
    cut_h = int(np.clip(round(h * cut_rat), h // 6, h // 2))
    cut_w = int(np.clip(round(w * cut_rat), w // 6, w // 2))
    cy = random.randint(0, h - 1)
    cx = random.randint(0, w - 1)
    y1 = max(0, cy - cut_h // 2)
    y2 = min(h, y1 + cut_h)
    x1 = max(0, cx - cut_w // 2)
    x2 = min(w, x1 + cut_w)

    x_mix = x.clone()
    m_mix = mask.clone()
    x_mix[elig, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
    m_mix[elig, y1:y2, x1:x2] = mask[perm, y1:y2, x1:x2]
    return x_mix, m_mix


def train_stage1_fold(
    dev_fold: int,
    model: nn.Module,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    arch_tag: str = "seresnext50",
) -> str:
    tr_df = dense_patches_df[dense_patches_df["cv_fold"] != dev_fold].reset_index(
        drop=True
    )
    dv_df = dense_patches_df[dense_patches_df["cv_fold"] == dev_fold].reset_index(
        drop=True
    )

    tr_ds = DenseHeatmapDataset(tr_df, is_train=True)
    dv_ds = DenseHeatmapDataset(dv_df, is_train=False)

    tr_loader = DataLoader(
        tr_ds,
        batch_size=TRAIN_CONFIG["stage1_batch_size"],
        sampler=build_dense_sampler(tr_df),
        num_workers=TRAIN_CONFIG["num_workers"],
        pin_memory=(DEVICE.type == "cuda"),
        persistent_workers=(TRAIN_CONFIG["num_workers"] > 0),
        drop_last=True,
    )
    dv_loader = DataLoader(
        dv_ds,
        batch_size=TRAIN_CONFIG["stage1_batch_size"],
        shuffle=False,
        num_workers=TRAIN_CONFIG["num_workers"],
        pin_memory=(DEVICE.type == "cuda"),
        persistent_workers=(TRAIN_CONFIG["num_workers"] > 0),
        drop_last=False,
    )

    epochs = TRAIN_CONFIG["stage1_epochs"]
    total_steps = epochs * len(tr_loader)
    scheduler = build_warmup_cosine_scheduler(
        optimizer, total_steps=total_steps, warmup_ratio=0.08, min_lr_ratio=0.02
    )
    scaler = make_grad_scaler()
    ema = ModelEMA(model, decay=MODEL_CONFIG["stage1"]["ema_decay"])

    ckpt_path = os.path.join(WORKING_DIR, f"stage1_{arch_tag}_fold{dev_fold}_best.pt")
    best_score = -1.0
    no_improve = 0
    cutmix_p = float(TRAIN_CONFIG.get("stage1_cutmix_prob", 0.40))

    print(
        f"[Stage 1 | {arch_tag} | Fold {dev_fold}] Train patches={len(tr_ds)}, "
        f"Dev patches={len(dv_ds)}, Epochs={epochs}"
    )

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss_sum = 0.0
        n_steps = 0

        for x, mask, is_part in tr_loader:
            x = x.to(DEVICE, non_blocking=True)
            mask = mask.to(DEVICE, non_blocking=True)
            is_part = is_part.to(DEVICE, non_blocking=True)

            if random.random() < cutmix_p:
                x, mask = _apply_safe_cutmix_dense(x, mask, is_part)

            optimizer.zero_grad(set_to_none=True)
            with make_autocast():
                out = model(x)
                loss, _ = criterion(out, mask, is_partial=is_part)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), TRAIN_CONFIG["grad_clip"]
            )
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update(model)

            tr_loss_sum += float(loss.item())
            n_steps += 1

        if epoch < 4:
            best_ep_m = evaluate_stage1(model, dv_loader, criterion)
            use_ema = False
        else:
            best_ep_m = evaluate_stage1(ema.module, dv_loader, criterion)
            use_ema = True

        saved_flag = ""
        if best_ep_m["score"] > best_score:
            best_score = best_ep_m["score"]
            no_improve = 0
            best_state = (ema.module if use_ema else model).state_dict()
            torch.save(best_state, ckpt_path)
            saved_flag = " *BEST*"
        else:
            no_improve += 1

        print(
            f"[Stage 1 {arch_tag} F{dev_fold}] Ep {epoch:02d}/{epochs} | "
            f"tr_loss={tr_loss_sum / max(n_steps, 1):.4f} | "
            f"dev_loss={best_ep_m['loss']:.4f} | dice={best_ep_m['soft_dice']:.4f} | "
            f"pres_auc={best_ep_m['pres_auc']:.4f} | score={best_ep_m['score']:.4f} "
            f"({'EMA' if use_ema else 'RAW'}) | {time.time() - t0:.1f}s{saved_flag}"
        )

        if no_improve >= TRAIN_CONFIG["stage1_patience"] and epoch >= 5:
            break

    del ema, scaler, scheduler, tr_loader, dv_loader, tr_ds, dv_ds
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return ckpt_path


@torch.no_grad()
def evaluate_stage2(model: nn.Module, loader: DataLoader, criterion: nn.Module) -> dict:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    logits_all = []
    labels_all = []

    for x20, x10, tab, y in loader:
        x20 = x20.to(DEVICE, non_blocking=True)
        x10 = x10.to(DEVICE, non_blocking=True)
        tab = tab.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)

        with make_autocast():
            out = model(x20, x10, tab)
            loss, _ = criterion(out, y)

        total_loss += float(loss.item())
        n_batches += 1
        logits_all.append(out["logit"].float().view(-1).cpu().numpy())
        labels_all.append(y.view(-1).cpu().numpy())

    logits_np = np.concatenate(logits_all)
    labels_np = np.concatenate(labels_all)
    probs_np = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -30.0, 30.0)))

    if len(np.unique(labels_np)) > 1:
        auc = float(roc_auc_score(labels_np, probs_np))
        ap = float(average_precision_score(labels_np, probs_np))
        neg_scores = probs_np[labels_np == 0]
        pos_scores = probs_np[labels_np == 1]
        thr_2fpr = (
            float(np.percentile(neg_scores, 98.0)) if neg_scores.size > 0 else 0.5
        )
        tpr_2fpr = (
            float((pos_scores >= thr_2fpr).mean()) if pos_scores.size > 0 else 0.0
        )
    else:
        auc, ap, tpr_2fpr = 0.5, 0.5, 0.0

    sel_score = 0.45 * auc + 0.35 * ap + 0.20 * tpr_2fpr
    return {
        "loss": total_loss / max(n_batches, 1),
        "auc": auc,
        "ap": ap,
        "tpr_2fpr": tpr_2fpr,
        "score": sel_score,
        "logits": logits_np,
        "labels": labels_np,
    }


def fit_temperature_scaler(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit 1-parameter temperature T > 0 strictly on internal dev fold logits."""
    y = labels.astype(np.float64)
    z = logits.astype(np.float64)

    def nll(temp: float) -> float:
        scaled = np.clip(z / temp, -35.0, 35.0)
        return float(np.mean(np.logaddexp(0.0, scaled) - y * scaled))

    res = minimize_scalar(nll, bounds=(0.4, 4.0), method="bounded")
    return float(np.clip(res.x, 0.4, 4.0))


def train_stage2_fold(
    dev_fold: int,
    model: nn.Module,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    hard_neg_df: Optional[pd.DataFrame] = None,
    hard_neg_features_scaled: Optional[np.ndarray] = None,
    hard_neg_20x_paths: Optional[Tuple[str, str]] = None,
    hard_neg_10x_paths: Optional[Tuple[str, str]] = None,
    arch_tag: str = "densenet121_resnet34d",
) -> Tuple[str, float]:
    tr_base_df = dual_patches_work_df[
        dual_patches_work_df["cv_fold"] != dev_fold
    ].reset_index(drop=True)
    dv_df = dual_patches_work_df[
        dual_patches_work_df["cv_fold"] == dev_fold
    ].reset_index(drop=True)

    n_mined_added = 0
    if (
        hard_neg_df is not None
        and len(hard_neg_df) > 0
        and hard_neg_features_scaled is not None
    ):
        # Strictly fold-isolated: only add mined FPs from folds != dev_fold
        tr_hn_df = hard_neg_df[hard_neg_df["cv_fold"] != dev_fold].reset_index(
            drop=True
        )
        assert set(tr_hn_df["slide_id"]).isdisjoint(
            set(dv_df["slide_id"])
        ), "Fold leakage detected in Stage 2 hard negatives!"
        assert set(tr_hn_df["slide_id"]).isdisjoint(
            set(val_df["slide_id"])
        ), "Validation leakage detected in Stage 2 hard negatives!"
        n_mined_added = len(tr_hn_df)
        tr_df = pd.concat([tr_base_df, tr_hn_df], ignore_index=True)
    else:
        tr_df = tr_base_df

    tr_ds = DualScaleVerifierDataset(
        tr_df,
        dual_features_scaled,
        is_train=True,
        extra_scaled_features=hard_neg_features_scaled,
        extra_20x_paths=hard_neg_20x_paths,
        extra_10x_paths=hard_neg_10x_paths,
    )
    dv_ds = DualScaleVerifierDataset(dv_df, dual_features_scaled, is_train=False)

    tr_loader = DataLoader(
        tr_ds,
        batch_size=TRAIN_CONFIG["stage2_batch_size"],
        sampler=build_dual_sampler(tr_df),
        num_workers=TRAIN_CONFIG["num_workers"],
        pin_memory=(DEVICE.type == "cuda"),
        persistent_workers=(TRAIN_CONFIG["num_workers"] > 0),
        drop_last=True,
    )
    dv_loader = DataLoader(
        dv_ds,
        batch_size=TRAIN_CONFIG["stage2_batch_size"],
        shuffle=False,
        num_workers=TRAIN_CONFIG["num_workers"],
        pin_memory=(DEVICE.type == "cuda"),
        persistent_workers=(TRAIN_CONFIG["num_workers"] > 0),
        drop_last=False,
    )

    epochs = TRAIN_CONFIG["stage2_epochs"]
    total_steps = epochs * len(tr_loader)
    scheduler = build_warmup_cosine_scheduler(
        optimizer, total_steps=total_steps, warmup_ratio=0.08, min_lr_ratio=0.02
    )
    scaler = make_grad_scaler()
    ema = ModelEMA(model, decay=MODEL_CONFIG["stage2"]["ema_decay"])

    ckpt_path = os.path.join(WORKING_DIR, f"stage2_{arch_tag}_fold{dev_fold}_best.pt")
    best_score = -1.0
    best_logits = None
    best_labels = None
    no_improve = 0

    print(
        f"[Stage 2 | {arch_tag} | Fold {dev_fold}] Train patches={len(tr_ds)} "
        f"(incl. {n_mined_added} fold-isolated Stage-1 FPs), "
        f"Dev patches={len(dv_ds)}, Epochs={epochs}"
    )

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss_sum = 0.0
        n_steps = 0

        for x20, x10, tab, y in tr_loader:
            x20 = x20.to(DEVICE, non_blocking=True)
            x10 = x10.to(DEVICE, non_blocking=True)
            tab = tab.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with make_autocast():
                out = model(x20, x10, tab)
                loss, _ = criterion(out, y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), TRAIN_CONFIG["grad_clip"]
            )
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update(model)

            tr_loss_sum += float(loss.item())
            n_steps += 1

        if epoch < 4:
            best_ep_m = evaluate_stage2(model, dv_loader, criterion)
            use_ema = False
        else:
            best_ep_m = evaluate_stage2(ema.module, dv_loader, criterion)
            use_ema = True

        saved_flag = ""
        if best_ep_m["score"] > best_score:
            best_score = best_ep_m["score"]
            best_logits = best_ep_m["logits"]
            best_labels = best_ep_m["labels"]
            no_improve = 0
            best_state = (ema.module if use_ema else model).state_dict()
            torch.save(best_state, ckpt_path)
            saved_flag = " *BEST*"
        else:
            no_improve += 1

        print(
            f"[Stage 2 {arch_tag} F{dev_fold}] Ep {epoch:02d}/{epochs} | "
            f"tr_loss={tr_loss_sum / max(n_steps, 1):.4f} | "
            f"dev_loss={best_ep_m['loss']:.4f} | auc={best_ep_m['auc']:.4f} | "
            f"ap={best_ep_m['ap']:.4f} | tpr@2%fpr={best_ep_m['tpr_2fpr']:.4f} "
            f"({'EMA' if use_ema else 'RAW'}) | {time.time() - t0:.1f}s{saved_flag}"
        )

        if no_improve >= TRAIN_CONFIG["stage2_patience"] and epoch >= 5:
            break

    temp = fit_temperature_scaler(best_logits, best_labels)
    print(f"[Stage 2 {arch_tag} F{dev_fold}] Fitted dev temperature T={temp:.4f}")

    del ema, scaler, scheduler, tr_loader, dv_loader, tr_ds, dv_ds
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return ckpt_path, temp


# ==============================================================================
# 19. TRAIN 4-MODEL HETEROGENEOUS STAGE 1 ENSEMBLE (STRICTLY INSIDE SPLIT == 'TRAIN')
# ==============================================================================
# Offload Stage 2 to CPU while training Stage 1 (Stage 2 trains after OOF FP mining)
stage2_model.cpu()
del stage2_optimizer
if torch.cuda.is_available():
    torch.cuda.empty_cache()
gc.collect()

stage1_ckpts = {}
STAGE1_FOLD_MODELS = {f: [] for f in TRAIN_CONFIG["oof_folds"]}
s1_backbones = list(TRAIN_CONFIG["stage1_backbones"])


def _arch_tag_from_backbone(backbone_name: str) -> str:
    return "convnext_small" if "convnext" in backbone_name.lower() else "seresnext50"


for fold_idx in TRAIN_CONFIG["oof_folds"]:
    for b_idx, b_name in enumerate(s1_backbones):
        arch_tag = _arch_tag_from_backbone(b_name)
        if fold_idx == 0 and b_idx == 0 and b_name == MODEL_CONFIG["stage1"]["backbone"]:
            m_s1, c_s1, opt_s1 = stage1_model, stage1_criterion, stage1_optimizer
            ckpt = train_stage1_fold(
                dev_fold=fold_idx,
                model=m_s1,
                criterion=c_s1,
                optimizer=opt_s1,
                arch_tag=arch_tag,
            )
            stage1_ckpts[(arch_tag, fold_idx)] = ckpt
            m_s1.cpu()
            del stage1_optimizer
        else:
            m_s1, c_s1, opt_s1 = build_stage1_components(
                pretrained=MODEL_CONFIG["stage1"]["pretrained"],
                device=DEVICE,
                backbone_name=b_name,
            )
            ckpt = train_stage1_fold(
                dev_fold=fold_idx,
                model=m_s1,
                criterion=c_s1,
                optimizer=opt_s1,
                arch_tag=arch_tag,
            )
            stage1_ckpts[(arch_tag, fold_idx)] = ckpt
            m_s1.cpu()
            del opt_s1, c_s1

        STAGE1_FOLD_MODELS[fold_idx].append((arch_tag, m_s1))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

# Load all 4 best Stage 1 checkpoints onto GPU in eval mode for OOF scanning
for fold_idx in TRAIN_CONFIG["oof_folds"]:
    loaded_models = []
    for arch_tag, m_s1 in STAGE1_FOLD_MODELS[fold_idx]:
        ckpt_path = stage1_ckpts[(arch_tag, fold_idx)]
        m_s1.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
        m_s1.to(DEVICE).eval()
        loaded_models.append(m_s1)
    STAGE1_FOLD_MODELS[fold_idx] = loaded_models

print(
    f"[Stage 1 Training Complete] 4-model heterogeneous ensemble "
    f"({len(TRAIN_CONFIG['oof_folds'])} folds x {len(s1_backbones)} backbones) "
    f"ready in {time.time() - t_step3_start:.1f}s"
)


# ==============================================================================
# 20. UNIFIED WHOLE-SLIDE INFERENCE ENGINE (IDENTICAL FOR OOF, VAL & TEST)
# ==============================================================================
GPU_INFER_LOCK = threading.Lock()


def _make_blend_window(size: int) -> np.ndarray:
    w1d = np.hanning(size + 2)[1:-1].astype(np.float32)
    w1d = np.clip(w1d, 0.15, 1.0)
    return np.outer(w1d, w1d).astype(np.float32)


HM_MPP = float(INFER_CONFIG["hm_mpp"])
DENSE_MPP = float(DATA_CONFIG["dense_target_mpp"])
DENSE_TILE_PX = int(DATA_CONFIG["dense_patch_size"])
HM_RATIO = int(round(HM_MPP / DENSE_MPP))
HM_TILE_PX = DENSE_TILE_PX // HM_RATIO
HM_STRIDE_PX = int(INFER_CONFIG["dense_stride_px"]) // HM_RATIO
BLEND_WIN = _make_blend_window(HM_TILE_PX)


def build_5ch_pathology_batch_gpu(
    rgb_u8_batch: np.ndarray, stats: dict
) -> torch.Tensor:
    """Exact GPU equivalent of build_5ch_pathology_tensor for (B, H, W, 3) uint8 RGB."""
    rgb_f = torch.from_numpy(rgb_u8_batch).to(
        DEVICE, dtype=torch.float32, non_blocking=True
    )
    rgb_mean = rgb_f.new_tensor([0.485, 0.456, 0.406]).view(1, 1, 1, 3)
    rgb_std = rgb_f.new_tensor([0.229, 0.224, 0.225]).view(1, 1, 1, 3)
    rgb_norm = (rgb_f / 255.0 - rgb_mean) / rgb_std

    od = -torch.log10(torch.clamp(rgb_f, min=1.0) / 255.0)
    stain_inv = rgb_f.new_tensor(HE_STAIN_INV)
    hed = torch.matmul(od, stain_inv)
    h_norm = torch.clamp(
        (hed[..., 0] - float(stats["hed_h_mean"]))
        / max(float(stats["hed_h_std"]), 1e-4),
        -4.0,
        5.0,
    )
    e_norm = torch.clamp(
        (hed[..., 1] - float(stats["hed_e_mean"]))
        / max(float(stats["hed_e_std"]), 1e-4),
        -4.0,
        5.0,
    )
    stacked = torch.cat([rgb_norm, h_norm.unsqueeze(-1), e_norm.unsqueeze(-1)], dim=-1)
    return stacked.permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def _run_stage1_gpu_batch(
    batch_rgb_u8: np.ndarray, stage1_models: List[nn.Module]
) -> Tuple[np.ndarray, np.ndarray]:
    with GPU_INFER_LOCK:
        x = build_5ch_pathology_batch_gpu(batch_rgb_u8, feature_stats)

        seg_prob_acc = None
        pres_prob_acc = None
        n_passes = 0

        with make_autocast():
            for idx_m, m in enumerate(stage1_models):
                if idx_m % 2 == 1:
                    out = m(torch.flip(x, dims=[-1]))
                    p_seg = torch.flip(
                        torch.sigmoid(out["seg_logits"].float()), dims=[-1]
                    )
                    p_pres = torch.sigmoid(out["presence_logit"].float().view(-1))
                else:
                    out = m(x)
                    p_seg = torch.sigmoid(out["seg_logits"].float())
                    p_pres = torch.sigmoid(out["presence_logit"].float().view(-1))
                if seg_prob_acc is None:
                    seg_prob_acc = p_seg
                    pres_prob_acc = p_pres
                else:
                    seg_prob_acc = seg_prob_acc + p_seg
                    pres_prob_acc = pres_prob_acc + p_pres
                n_passes += 1

        seg_prob = seg_prob_acc / float(n_passes)
        pres_prob = pres_prob_acc / float(n_passes)

        hm_avg = F.avg_pool2d(seg_prob, kernel_size=HM_RATIO, stride=HM_RATIO)
        hm_max = F.max_pool2d(seg_prob, kernel_size=HM_RATIO, stride=HM_RATIO)
        hm_blk = (0.55 * hm_avg + 0.45 * hm_max).squeeze(1).cpu().numpy()
        pres_np = pres_prob.cpu().numpy()
        return hm_blk.astype(np.float32), pres_np.astype(np.float32)


@torch.no_grad()
def _run_stage2_gpu_batch(
    x20_arr: np.ndarray,
    x10_arr: np.ndarray,
    tab_arr: np.ndarray,
    stage2_model_temp_pairs: List[Tuple],
    use_d4_tta: bool = True,
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    n = x20_arr.shape[0]
    bs = int(INFER_CONFIG["stage2_batch_size"])
    norm_pairs = [
        (item[0], float(item[1]), str(item[2]) if len(item) >= 3 else "arch0")
        for item in stage2_model_temp_pairs
    ]
    arch_names = sorted({a for _, _, a in norm_pairs})

    fused_logits_out = np.zeros(n, dtype=np.float32)
    prob_20_out = np.zeros(n, dtype=np.float32)
    prob_10_out = np.zeros(n, dtype=np.float32)
    arch_min_out = np.zeros(n, dtype=np.float32)
    arch_max_out = np.zeros(n, dtype=np.float32)
    arch_diff_out = np.zeros(n, dtype=np.float32)

    with GPU_INFER_LOCK:
        for start in range(0, n, bs):
            end = min(n, start + bs)
            cur_n = end - start
            t20 = build_5ch_pathology_batch_gpu(x20_arr[start:end], feature_stats)
            t10 = build_5ch_pathology_batch_gpu(x10_arr[start:end], feature_stats)
            ttab = torch.from_numpy(tab_arr[start:end]).to(DEVICE, non_blocking=True)

            if use_d4_tta:
                views = [
                    (t20, t10),
                    (torch.flip(t20, dims=[-1]), torch.flip(t10, dims=[-1])),
                    (
                        torch.rot90(t20, 1, dims=[-2, -1]),
                        torch.rot90(t10, 1, dims=[-2, -1]),
                    ),
                    (
                        torch.rot90(t20, 3, dims=[-2, -1]),
                        torch.rot90(t10, 3, dims=[-2, -1]),
                    ),
                ]
            else:
                views = [(t20, t10)]

            arch_logit_sums = {
                a: torch.zeros(cur_n, device=DEVICE, dtype=torch.float32)
                for a in arch_names
            }
            arch_cnts = {a: 0 for a in arch_names}
            p20_sum = torch.zeros(cur_n, device=DEVICE, dtype=torch.float32)
            p10_sum = torch.zeros(cur_n, device=DEVICE, dtype=torch.float32)
            cnt = 0

            with make_autocast():
                for m, temp, arch_name in norm_pairs:
                    for v20, v10 in views:
                        out = m(v20, v10, ttab)
                        z_main = out["logit"].float().view(-1) / temp
                        z_20 = out["logit_20x"].float().view(-1) / temp
                        z_10 = out["logit_10x"].float().view(-1) / temp
                        arch_logit_sums[arch_name] += z_main
                        arch_cnts[arch_name] += 1
                        p20_sum += torch.sigmoid(z_20)
                        p10_sum += torch.sigmoid(z_10)
                        cnt += 1

            arch_mean_logits = [
                arch_logit_sums[a] / float(max(arch_cnts[a], 1)) for a in arch_names
            ]
            stacked_logits = torch.stack(arch_mean_logits, dim=0)
            fused_z = stacked_logits.mean(dim=0)
            arch_probs = torch.sigmoid(stacked_logits.clamp(-30.0, 30.0))
            a_min = arch_probs.min(dim=0).values
            a_max = arch_probs.max(dim=0).values

            fused_logits_out[start:end] = fused_z.cpu().numpy()
            prob_20_out[start:end] = (p20_sum / float(cnt)).cpu().numpy()
            prob_10_out[start:end] = (p10_sum / float(cnt)).cpu().numpy()
            arch_min_out[start:end] = a_min.cpu().numpy()
            arch_max_out[start:end] = a_max.cpu().numpy()
            arch_diff_out[start:end] = (a_max - a_min).cpu().numpy()

    fused_probs = 1.0 / (1.0 + np.exp(-np.clip(fused_logits_out, -30.0, 30.0)))
    return (
        fused_probs.astype(np.float32),
        fused_logits_out.astype(np.float32),
        prob_20_out.astype(np.float32),
        prob_10_out.astype(np.float32),
        arch_min_out.astype(np.float32),
        arch_max_out.astype(np.float32),
        arch_diff_out.astype(np.float32),
    )


_MORPH_IDX_NUC_AREA = PATHOLOGY_FEATURE_NAMES.index("nuclear_area_frac")
_MORPH_IDX_DARK_NUC = PATHOLOGY_FEATURE_NAMES.index("dark_nuclear_frac")
_MORPH_IDX_BLOB_MEAN = PATHOLOGY_FEATURE_NAMES.index("nuclear_blob_mean_area")
_MORPH_IDX_HE_P90 = PATHOLOGY_FEATURE_NAMES.index("he_ratio_p90")
_MORPH_IDX_LAP_VAR = PATHOLOGY_FEATURE_NAMES.index("laplacian_var_h")


def _extract_blob_candidates_from_heatmap(
    hm_prob: np.ndarray,
    hm_pres: np.ndarray,
    dist_um: np.ndarray,
    hema_map: np.ndarray,
    meta: dict,
) -> List[dict]:
    """
    Connected-component-first hierarchical candidate extraction on 5.0 um/px heatmaps:
      1. Guarantees one distance-transform-centered primary peak per connected component
         so macrometastases never starve satellite micrometastases.
      2. Adds distance-spaced (260 um, capped) sub-peaks ONLY inside large (>400 um)
         components after primary component coverage is secured.
      3. Computes pairwise same-component line-segment min-valley ratios on hm_det
         for topographic prominence and valley-aware NMS.
    """
    hm_h, hm_w = hm_prob.shape
    mpp_x, mpp_y = float(meta["mpp_x"]), float(meta["mpp_y"])
    w0, h0 = int(meta["width0"]), int(meta["height0"])
    ov_lvl = int(meta["overview_level"])
    ov_ds_x, ov_ds_y = meta["level_downsamples"][ov_lvl]
    ov_h, ov_w = dist_um.shape
    slide_tissue_mm2 = float(meta["stain_stats"]["tissue_area_mm2"])
    slide_h_median = float(meta["stain_stats"].get("h_median", 0.15))

    hm_f = hm_prob.astype(np.float32)
    hm_s5 = cv2.GaussianBlur(hm_f, (3, 3), 0.8)
    hm_s15 = cv2.GaussianBlur(hm_f, (13, 13), 3.0)
    hm_det = cv2.GaussianBlur(hm_f, (5, 5), 1.0)

    max_cand = int(INFER_CONFIG["max_candidates_per_slide"])
    min_blob_px = int(INFER_CONFIG["min_blob_area_px"])
    seed_thr = float(INFER_CONFIG["seed_prob_thr"])
    backup_thr = float(INFER_CONFIG["backup_prob_thr"])
    fp_px = max(3, int(round(INFER_CONFIG["peak_footprint_um"] / HM_MPP)) | 1)
    subpeak_min_comp_um = float(INFER_CONFIG.get("subpeak_min_comp_diam_um", 400.0))
    subpeak_min_dist_um = float(INFER_CONFIG.get("subpeak_min_dist_um", 260.0))
    max_subpeaks_per_comp = int(INFER_CONFIG.get("max_subpeaks_per_comp", 6))

    # 1. Connected-component segmentation: primary seed components + disjoint backup components
    bin_seed = (hm_det >= seed_thr).astype(np.uint8)
    n_seed, cc_seed, stats_seed, _ = cv2.connectedComponentsWithStats(
        bin_seed, connectivity=8
    )

    comp_records = []
    comp_id_counter = 0

    def _inspect_component(cc_map, stats_row, lbl: int, comp_thr: float, tier: int):
        nonlocal comp_id_counter
        area_px = int(stats_row[cv2.CC_STAT_AREA])
        bx0 = int(stats_row[cv2.CC_STAT_LEFT])
        by0 = int(stats_row[cv2.CC_STAT_TOP])
        bw = int(stats_row[cv2.CC_STAT_WIDTH])
        bh = int(stats_row[cv2.CC_STAT_HEIGHT])
        bx1, by1 = bx0 + bw, by0 + bh

        sub_det = hm_det[by0:by1, bx0:bx1]
        sub_f = hm_f[by0:by1, bx0:bx1]
        sub_mask = cc_map[by0:by1, bx0:bx1] == lbl
        comp_max = float(sub_det[sub_mask].max())
        if area_px < min_blob_px and comp_max < 0.12:
            return

        # Distance-transform-centered primary peak within high-confidence core
        core_thr = max(comp_thr, 0.85 * comp_max)
        core_mask = sub_mask & (sub_det >= core_thr)
        if not core_mask.any():
            core_mask = sub_mask
        dt_core = ndimage.distance_transform_edt(
            np.pad(core_mask.astype(np.uint8), 1, mode="constant", constant_values=0)
        )[1:-1, 1:-1].astype(np.float32)
        dt_max = float(dt_core.max())
        dt_norm = (dt_core / dt_max) if dt_max > 0.0 else np.zeros_like(dt_core)

        prim_score = np.where(
            core_mask,
            sub_det + (0.04 * comp_max) * dt_norm + 1e-3 * sub_f,
            -1.0,
        )
        flat_best = int(np.argmax(prim_score))
        ly, lx = divmod(flat_best, bw)
        py, px = by0 + ly, bx0 + lx

        # Outer 1-pixel ring mean on hm_det for primary peak prominence
        py0, py1 = max(0, by0 - 1), min(hm_h, by1 + 1)
        px0, px1 = max(0, bx0 - 1), min(hm_w, bx1 + 1)
        pad_mask = (cc_map[py0:py1, px0:px1] == lbl).astype(np.uint8)
        dil = cv2.dilate(pad_mask, np.ones((3, 3), dtype=np.uint8)) > 0
        border = dil & (pad_mask == 0)
        comp_outer_val = (
            float(np.mean(hm_det[py0:py1, px0:px1][border])) if border.any() else 0.0
        )

        comp_area_um2 = float(area_px) * (HM_MPP**2)
        comp_equiv_diam_um = float(2.0 * math.sqrt(max(comp_area_um2, 1.0) / math.pi))
        comp_diag_um = float(math.hypot(bw * HM_MPP, bh * HM_MPP))
        comp_span_um = max(comp_equiv_diam_um, comp_diag_um)

        comp_id_counter += 1
        comp_records.append(
            {
                "component_id": comp_id_counter,
                "tier": tier,
                "lbl": lbl,
                "cc_is_seed": (tier == 0),
                "bbox": (by0, by1, bx0, bx1),
                "comp_max": comp_max,
                "comp_area_px": area_px,
                "comp_area_um2": comp_area_um2,
                "comp_area_log_um2": float(math.log1p(comp_area_um2)),
                "comp_span_um": comp_span_um,
                "comp_outer_val": comp_outer_val,
                "primary_yx": (py, px),
            }
        )

    for lbl in range(1, n_seed):
        _inspect_component(cc_seed, stats_seed[lbl], lbl, seed_thr, tier=0)

    # Disjoint backup components (hm_det >= backup_thr without any seed pixel)
    bin_backup = (hm_det >= backup_thr).astype(np.uint8)
    n_bk, cc_bk, stats_bk, _ = cv2.connectedComponentsWithStats(
        bin_backup, connectivity=8
    )
    if n_bk > 1:
        seed_overlap_lbls = set(np.unique(cc_bk[bin_seed > 0]).tolist())
        for lbl in range(1, n_bk):
            if lbl in seed_overlap_lbls:
                continue
            _inspect_component(cc_bk, stats_bk[lbl], lbl, backup_thr, tier=1)

    if not comp_records:
        return []

    # Prioritize seed components first, then by peak score & area
    comp_records.sort(
        key=lambda c: (-c["tier"], c["comp_max"], c["comp_area_px"]), reverse=True
    )
    if len(comp_records) > max_cand:
        comp_records = comp_records[:max_cand]

    # Step 1: Guarantee 1 primary peak per connected component
    peak_entries = []
    comp_by_id = {}
    for crecord in comp_records:
        cid = crecord["component_id"]
        comp_by_id[cid] = crecord
        py, px = crecord["primary_yx"]
        peak_entries.append(
            {
                "py": py,
                "px": px,
                "component_id": cid,
                "is_component_primary": 1.0,
                "comp_area_log_um2": crecord["comp_area_log_um2"],
                "comp_outer_val": crecord["comp_outer_val"],
            }
        )

    # Step 2: Add distance-spaced (260 um, capped) sub-peaks ONLY in large (>400 um) seed components
    rem_slots = max_cand - len(peak_entries)
    if rem_slots > 0:
        subpeak_queues = []
        for crecord in comp_records:
            if not crecord["cc_is_seed"] or crecord["comp_span_um"] <= subpeak_min_comp_um:
                continue
            by0, by1, bx0, bx1 = crecord["bbox"]
            sub_det = hm_det[by0:by1, bx0:bx1]
            sub_f = hm_f[by0:by1, bx0:bx1]
            sub_mask = cc_seed[by0:by1, bx0:bx1] == crecord["lbl"]
            dt_all = ndimage.distance_transform_edt(
                np.pad(sub_mask.astype(np.uint8), 1, mode="constant", constant_values=0)
            )[1:-1, 1:-1].astype(np.float32)
            dt_all_max = float(dt_all.max())
            dt_all_norm = (
                (dt_all / dt_all_max) if dt_all_max > 0.0 else np.zeros_like(dt_all)
            )
            sub_rank = np.where(
                sub_mask,
                sub_det + 1e-3 * sub_f + (2e-3 * crecord["comp_max"]) * dt_all_norm,
                -1.0,
            )
            loc_max = ndimage.maximum_filter(sub_rank, size=fp_px)
            sub_thr = max(seed_thr, 0.20 * crecord["comp_max"])
            is_sp = sub_mask & (sub_rank == loc_max) & (sub_det >= sub_thr)
            sy_arr, sx_arr = np.where(is_sp)
            if sy_arr.size == 0:
                continue
            sp_scores = sub_rank[sy_arr, sx_arr]
            sp_order = np.argsort(sp_scores)[::-1]

            comp_selected = [crecord["primary_yx"]]
            comp_subpeaks = []
            for idx_s in sp_order:
                if len(comp_subpeaks) >= max_subpeaks_per_comp:
                    break
                spy = by0 + int(sy_arr[idx_s])
                spx = bx0 + int(sx_arr[idx_s])
                if any(
                    math.hypot(spy - oy, spx - ox) * HM_MPP < subpeak_min_dist_um
                    for (oy, ox) in comp_selected
                ):
                    continue
                comp_selected.append((spy, spx))
                comp_subpeaks.append(
                    {
                        "py": spy,
                        "px": spx,
                        "component_id": crecord["component_id"],
                        "is_component_primary": 0.0,
                        "comp_area_log_um2": crecord["comp_area_log_um2"],
                        "comp_outer_val": crecord["comp_outer_val"],
                    }
                )
            if comp_subpeaks:
                subpeak_queues.append(comp_subpeaks)

        # Round-robin across large components so no single macro starves another
        q_idx = 0
        while rem_slots > 0 and subpeak_queues:
            active_queues = []
            for q in subpeak_queues:
                if rem_slots <= 0:
                    break
                if q_idx < len(q):
                    peak_entries.append(q[q_idx])
                    rem_slots -= 1
                    if q_idx + 1 < len(q):
                        active_queues.append(q)
            subpeak_queues = active_queues
            q_idx += 1

    # Step 3: Compute pairwise same-component line-segment min-valley ratios & prominence
    n_peaks = len(peak_entries)
    same_comp_valleys: List[Dict[int, float]] = [{} for _ in range(n_peaks)]
    same_comp_vmins: List[Dict[int, float]] = [{} for _ in range(n_peaks)]
    peaks_by_comp: Dict[int, List[int]] = {}
    for idx_p, pe in enumerate(peak_entries):
        peaks_by_comp.setdefault(pe["component_id"], []).append(idx_p)

    for cid, idxs in peaks_by_comp.items():
        if len(idxs) < 2:
            continue
        for a_i in range(len(idxs)):
            i = idxs[a_i]
            py_i, px_i = peak_entries[i]["py"], peak_entries[i]["px"]
            vi_det = float(hm_det[py_i, px_i])
            for b_i in range(a_i + 1, len(idxs)):
                j = idxs[b_i]
                py_j, px_j = peak_entries[j]["py"], peak_entries[j]["px"]
                vj_det = float(hm_det[py_j, px_j])
                dist_px = math.hypot(py_j - py_i, px_j - px_i)
                n_pts = max(8, int(math.ceil(dist_px)) + 1)
                ys_line = np.clip(
                    np.round(np.linspace(py_i, py_j, n_pts)).astype(np.int32),
                    0,
                    hm_h - 1,
                )
                xs_line = np.clip(
                    np.round(np.linspace(px_i, px_j, n_pts)).astype(np.int32),
                    0,
                    hm_w - 1,
                )
                v_min = float(hm_det[ys_line, xs_line].min())
                v_ratio = float(
                    np.clip(v_min / max(min(vi_det, vj_det), 1e-4), 0.0, 1.0)
                )
                same_comp_valleys[i][j] = v_ratio
                same_comp_valleys[j][i] = v_ratio
                same_comp_vmins[i][j] = v_min
                same_comp_vmins[j][i] = v_min

    crop_r = max(32, int(round(1500.0 / HM_MPP)))
    r_in = max(4, int(round(120.0 / HM_MPP)))
    r_out = max(r_in + 4, int(round(320.0 / HM_MPP)))

    candidates = []
    for cand_idx, pe in enumerate(peak_entries):
        py, px = pe["py"], pe["px"]
        cid = pe["component_id"]
        hm_peak = float(max(hm_f[py, px], hm_det[py, px]))
        hm_det_val = float(hm_det[py, px])
        local_thr = max(backup_thr, min(0.45 * hm_peak, 0.35))

        if pe["is_component_primary"] > 0.5:
            peak_prom = float(max(0.0, hm_peak - pe["comp_outer_val"]))
        else:
            higher_vmins = [
                v_min
                for j, v_min in same_comp_vmins[cand_idx].items()
                if float(hm_det[peak_entries[j]["py"], peak_entries[j]["px"]])
                > hm_det_val
                or peak_entries[j]["is_component_primary"] > 0.5
            ]
            saddle = max(higher_vmins) if higher_vmins else pe["comp_outer_val"]
            peak_prom = float(max(0.0, hm_peak - saddle))

        cy0, cy1 = max(0, py - crop_r), min(hm_h, py + crop_r + 1)
        cx0, cx1 = max(0, px - crop_r), min(hm_w, px + crop_r + 1)
        lpy, lpx = py - cy0, px - cx0

        sub_det = hm_det[cy0:cy1, cx0:cx1]
        sub_bin = (sub_det >= local_thr).astype(np.uint8)
        sub_bin[lpy, lpx] = 1

        _, cc_sub = cv2.connectedComponents(sub_bin, connectivity=8)
        peak_lbl = int(cc_sub[lpy, lpx])
        comp_sub = cc_sub == peak_lbl
        area_px = int(comp_sub.sum())

        if area_px < min_blob_px and hm_peak < seed_thr:
            ry0, ry1 = max(0, py - 3), min(hm_h, py + 4)
            rx0, rx1 = max(0, px - 3), min(hm_w, px + 4)
            vals = hm_f[ry0:ry1, rx0:rx1].ravel()
            area_px = max(1, int((vals >= backup_thr).sum()))
            major_px = math.sqrt(float(area_px))
            aspect_ratio = 1.0
            solidity = 1.0
        else:
            ys_c, xs_c = np.where(comp_sub)
            by0, by1 = int(ys_c.min()), int(ys_c.max()) + 1
            bx0, bx1 = int(xs_c.min()), int(xs_c.max()) + 1
            tight_comp = comp_sub[by0:by1, bx0:bx1]
            vals = hm_f[cy0 + by0 : cy0 + by1, cx0 + bx0 : cx0 + bx1][tight_comp]

            contours, _ = cv2.findContours(
                tight_comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if contours:
                cnt = max(contours, key=cv2.contourArea)
                rect_w, rect_h = cv2.minAreaRect(cnt)[1]
                major_px = max(float(rect_w), float(rect_h), 1.0)
                minor_px = max(min(float(rect_w), float(rect_h)), 1.0)
                aspect_ratio = major_px / minor_px
                hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
                cnt_area = max(float(cv2.contourArea(cnt)), float(area_px))
                solidity = float(np.clip(cnt_area / max(hull_area, 1.0), 0.0, 1.0))
            else:
                h_b, w_b = by1 - by0, bx1 - bx0
                major_px = float(max(w_b, h_b, 1))
                aspect_ratio = float(max(w_b, h_b, 1)) / float(max(min(w_b, h_b), 1))
                solidity = 1.0

        hm_mean = float(np.mean(vals))
        hm_p90 = float(np.percentile(vals, 90))
        hm_p75 = float(np.percentile(vals, 75))
        hm_std = float(np.std(vals))
        hm_mass = float(np.sum(vals) * (HM_MPP**2) / 1e4)
        hm_pres_val = float(hm_pres[py, px])
        hm_sharp_5_15 = float(hm_s5[py, px] - hm_s15[py, px])
        hm_peak_ratio = float(min(hm_peak / max(hm_mean, 1e-4), 20.0))

        sy0, sy1 = max(0, py - r_out), min(hm_h, py + r_out + 1)
        sx0, sx1 = max(0, px - r_out), min(hm_w, px + r_out + 1)
        yy, xx = np.ogrid[sy0:sy1, sx0:sx1]
        d2 = (yy - py) ** 2 + (xx - px) ** 2
        ring_mask = (d2 >= r_in * r_in) & (d2 <= r_out * r_out)
        if ring_mask.any():
            ring_mean = float(hm_f[sy0:sy1, sx0:sx1][ring_mask].mean())
        else:
            ring_mean = 0.0
        hm_contrast = hm_peak - ring_mean

        blob_area_um2 = float(area_px) * (HM_MPP**2)
        blob_log_area = float(math.log1p(blob_area_um2))
        blob_equiv_diam = float(2.0 * math.sqrt(max(blob_area_um2, 1.0) / math.pi))
        blob_major_um = float(major_px * HM_MPP)
        blob_is_micro = 1.0 if (150.0 <= blob_equiv_diam <= 2200.0) else 0.0

        x0_f = float(np.clip((px + 0.5) * (HM_MPP / mpp_x), 0.0, w0 - 1.0))
        y0_f = float(np.clip((py + 0.5) * (HM_MPP / mpp_y), 0.0, h0 - 1.0))

        ox = int(np.clip(round(x0_f / ov_ds_x), 0, ov_w - 1))
        oy = int(np.clip(round(y0_f / ov_ds_y), 0, ov_h - 1))
        subcap_um = float(dist_um[oy, ox])
        local_hema = float(hema_map[oy, ox])
        local_hema_ratio = float(
            np.clip(local_hema / max(slide_h_median, 0.05), 0.0, 10.0)
        )

        candidates.append(
            {
                "cand_idx": cand_idx,
                "component_id": int(cid),
                "same_comp_valleys": same_comp_valleys[cand_idx],
                "x0": x0_f,
                "y0": y0_f,
                "hm_peak_prob": hm_peak,
                "hm_mean_prob": hm_mean,
                "hm_p90_prob": hm_p90,
                "hm_p75_prob": hm_p75,
                "hm_std_prob": hm_std,
                "hm_integrated_mass": hm_mass,
                "hm_surround_contrast": hm_contrast,
                "hm_presence_prob": hm_pres_val,
                "hm_peak_sharpness_5_15": hm_sharp_5_15,
                "hm_peak_to_mean_ratio": hm_peak_ratio,
                "blob_area_um2": blob_area_um2,
                "blob_log_area_um2": blob_log_area,
                "blob_equiv_diam_um": blob_equiv_diam,
                "blob_major_axis_um": blob_major_um,
                "blob_aspect_ratio": float(min(aspect_ratio, 20.0)),
                "blob_solidity": solidity,
                "blob_is_micro_range": blob_is_micro,
                "subcapsular_dist_um": subcap_um,
                "local_hema_density": local_hema,
                "local_hema_vs_slide_ratio": local_hema_ratio,
                "slide_tissue_area_mm2": slide_tissue_mm2,
                "is_component_primary": float(pe["is_component_primary"]),
                "component_area_log_um2": float(pe["comp_area_log_um2"]),
                "peak_prominence": peak_prom,
            }
        )

    return candidates


def _extract_stage1_candidates_for_slide(
    reader: S3SlideReader,
    slide_id: str,
    stage1_models: List[nn.Module],
) -> List[dict]:
    """Run Stage-1 tiled 1.25 um/px heatmap scan and peak candidate extraction."""
    meta = slide_metadata[slide_id]
    w0, h0 = int(meta["width0"]), int(meta["height0"])
    mpp_x, mpp_y = float(meta["mpp_x"]), float(meta["mpp_y"])
    ov_lvl = int(meta["overview_level"])
    ov_ds_x, ov_ds_y = meta["level_downsamples"][ov_lvl]

    npz = np.load(os.path.join(TISSUE_MASK_DIR, f"{slide_id}.npz"))
    tissue_mask = npz["tissue_mask"]
    dist_um = npz["dist_um"].astype(np.float32)
    hema_map = npz["hema_map"].astype(np.float32)
    ov_h, ov_w = tissue_mask.shape

    if tissue_mask.sum() == 0:
        return []

    hm_w = max(HM_TILE_PX, int(math.ceil(w0 * mpp_x / HM_MPP)))
    hm_h = max(HM_TILE_PX, int(math.ceil(h0 * mpp_y / HM_MPP)))

    xs = list(range(0, max(1, hm_w - HM_TILE_PX + 1), HM_STRIDE_PX))
    if not xs or xs[-1] + HM_TILE_PX < hm_w:
        xs.append(max(0, hm_w - HM_TILE_PX))
    ys = list(range(0, max(1, hm_h - HM_TILE_PX + 1), HM_STRIDE_PX))
    if not ys or ys[-1] + HM_TILE_PX < hm_h:
        ys.append(max(0, hm_h - HM_TILE_PX))

    active_tiles = []
    for row_j, hy0 in enumerate(ys):
        y0_min = hy0 * (HM_MPP / mpp_y)
        y0_max = (hy0 + HM_TILE_PX) * (HM_MPP / mpp_y)
        oy0 = max(0, int(math.floor(y0_min / ov_ds_y)))
        oy1 = min(ov_h, int(math.ceil(y0_max / ov_ds_y)) + 1)
        if oy1 <= oy0:
            continue
        for col_i, hx0 in enumerate(xs):
            x0_min = hx0 * (HM_MPP / mpp_x)
            x0_max = (hx0 + HM_TILE_PX) * (HM_MPP / mpp_x)
            ox0 = max(0, int(math.floor(x0_min / ov_ds_x)))
            ox1 = min(ov_w, int(math.ceil(x0_max / ov_ds_x)) + 1)
            if ox1 <= ox0:
                continue
            if (
                float(tissue_mask[oy0:oy1, ox0:ox1].mean())
                >= INFER_CONFIG["min_tile_tissue_frac"]
            ):
                active_tiles.append(
                    (col_i, row_j, hx0, hy0, x0_min, y0_min, x0_max, y0_max)
                )

    if not active_tiles:
        return []

    hm_prob_acc = np.zeros((hm_h, hm_w), dtype=np.float32)
    hm_pres_acc = np.zeros((hm_h, hm_w), dtype=np.float32)
    hm_wgt_acc = np.zeros((hm_h, hm_w), dtype=np.float32)

    sg = int(INFER_CONFIG["supertile_grid"])
    buckets = {}
    for item in active_tiles:
        key = (item[0] // sg, item[1] // sg)
        buckets.setdefault(key, []).append(item)

    dense_lvl = reader.select_level_for_mpp(DENSE_MPP)
    ds_x, ds_y = reader.level_downsamples[dense_lvl]

    batch_tensors = []
    batch_coords = []
    s1_bs = int(INFER_CONFIG["stage1_batch_size"])

    def _flush_stage1_batch():
        if not batch_tensors:
            return
        arr = np.stack(batch_tensors, axis=0)
        hm_blks, pres_vals = _run_stage1_gpu_batch(arr, stage1_models)
        for blk, p_val, (hx0, hy0) in zip(hm_blks, pres_vals, batch_coords):
            vh = min(HM_TILE_PX, hm_h - hy0)
            vw = min(HM_TILE_PX, hm_w - hx0)
            w_sub = BLEND_WIN[:vh, :vw]
            hm_prob_acc[hy0 : hy0 + vh, hx0 : hx0 + vw] += blk[:vh, :vw] * w_sub
            hm_pres_acc[hy0 : hy0 + vh, hx0 : hx0 + vw] += p_val * w_sub
            hm_wgt_acc[hy0 : hy0 + vh, hx0 : hx0 + vw] += w_sub
        batch_tensors.clear()
        batch_coords.clear()

    for _, t_list in buckets.items():
        tile_lboxes = []
        for _, _, hx0, hy0, x0_min, y0_min, x0_max, y0_max in t_list:
            lx0 = int(round(x0_min / ds_x))
            ly0 = int(round(y0_min / ds_y))
            lx1 = max(lx0 + 1, int(round(x0_max / ds_x)))
            ly1 = max(ly0 + 1, int(round(y0_max / ds_y)))
            tile_lboxes.append((hx0, hy0, lx0, ly0, lx1, ly1))

        s_lx0 = min(b[2] for b in tile_lboxes)
        s_ly0 = min(b[3] for b in tile_lboxes)
        s_lx1 = max(b[4] for b in tile_lboxes)
        s_ly1 = max(b[5] for b in tile_lboxes)
        sw, sh = s_lx1 - s_lx0, s_ly1 - s_ly0

        if (
            sw <= INFER_CONFIG["max_supertile_px"]
            and sh <= INFER_CONFIG["max_supertile_px"]
        ):
            super_rgb = reader.read_level_region(dense_lvl, s_lx0, s_ly0, sw, sh)
            for hx0, hy0, lx0, ly0, lx1, ly1 in tile_lboxes:
                crop = super_rgb[
                    ly0 - s_ly0 : ly1 - s_ly0, lx0 - s_lx0 : lx1 - s_lx0
                ]
                if crop.shape[0] != DENSE_TILE_PX or crop.shape[1] != DENSE_TILE_PX:
                    interp = (
                        cv2.INTER_AREA
                        if crop.shape[1] > DENSE_TILE_PX
                        else cv2.INTER_LINEAR
                    )
                    crop = cv2.resize(
                        crop, (DENSE_TILE_PX, DENSE_TILE_PX), interpolation=interp
                    )
                batch_tensors.append(np.ascontiguousarray(crop))
                batch_coords.append((hx0, hy0))
                if len(batch_tensors) >= s1_bs:
                    _flush_stage1_batch()
        else:
            for hx0, hy0, lx0, ly0, lx1, ly1 in tile_lboxes:
                crop = reader.read_level_region(
                    dense_lvl, lx0, ly0, lx1 - lx0, ly1 - ly0
                )
                if crop.shape[0] != DENSE_TILE_PX or crop.shape[1] != DENSE_TILE_PX:
                    interp = (
                        cv2.INTER_AREA
                        if crop.shape[1] > DENSE_TILE_PX
                        else cv2.INTER_LINEAR
                    )
                    crop = cv2.resize(
                        crop, (DENSE_TILE_PX, DENSE_TILE_PX), interpolation=interp
                    )
                batch_tensors.append(np.ascontiguousarray(crop))
                batch_coords.append((hx0, hy0))
                if len(batch_tensors) >= s1_bs:
                    _flush_stage1_batch()

    _flush_stage1_batch()

    valid_hm = hm_wgt_acc > 1e-6
    hm_prob = np.zeros((hm_h, hm_w), dtype=np.float32)
    hm_pres = np.zeros((hm_h, hm_w), dtype=np.float32)
    hm_prob[valid_hm] = hm_prob_acc[valid_hm] / hm_wgt_acc[valid_hm]
    hm_pres[valid_hm] = hm_pres_acc[valid_hm] / hm_wgt_acc[valid_hm]

    tm_hm = cv2.resize(tissue_mask, (hm_w, hm_h), interpolation=cv2.INTER_NEAREST)
    dil_sz = max(7, int(round(160.0 / HM_MPP)) | 1)
    dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_sz, dil_sz))
    tm_hm_dil = cv2.dilate(tm_hm, dil_k) > 0
    hm_prob *= tm_hm_dil.astype(np.float32)

    return _extract_blob_candidates_from_heatmap(
        hm_prob, hm_pres, dist_um, hema_map, meta
    )


def _verify_stage2_candidates_for_slide(
    reader: S3SlideReader,
    slide_id: str,
    candidates: List[dict],
    stage2_model_temp_pairs: List[Tuple[nn.Module, float]],
) -> List[dict]:
    """
    5-point Stage-2 dual-scale (20x+10x) spatial probing with peak-offset
    refinement, 20x nuclear morphometry, and slide-context distance features.
    """
    if not candidates:
        return []

    meta = slide_metadata[slide_id]
    w0, h0 = int(meta["width0"]), int(meta["height0"])
    mpp_x, mpp_y = float(meta["mpp_x"]), float(meta["mpp_y"])

    cands = [dict(c) for c in candidates]
    ps = int(DATA_CONFIG["dual_patch_size"])
    offset_um = float(INFER_CONFIG["dual_probe_offset_um"])
    pad20 = max(1, int(round(offset_um / float(DATA_CONFIG["high_target_mpp"]))))
    pad10 = max(1, int(round(offset_um / float(DATA_CONFIG["mid_target_mpp"]))))
    big20_sz = ps + 2 * pad20
    big10_sz = ps + 2 * pad10

    # 4 cardinal spatial probe offsets in physical microns: N, S, W, E
    nb_offsets_um = [
        (0.0, -offset_um),
        (0.0, offset_um),
        (-offset_um, 0.0),
        (offset_um, 0.0),
    ]
    nb_slices_20 = [
        (0, pad20),
        (2 * pad20, pad20),
        (pad20, 0),
        (pad20, 2 * pad20),
    ]
    nb_slices_10 = [
        (0, pad10),
        (2 * pad10, pad10),
        (pad10, 0),
        (pad10, 2 * pad10),
    ]

    center_20, center_10, center_tab_raw = [], [], []
    nb_20, nb_10, nb_tab_raw = [], [], []

    for cand in cands:
        cx0, cy0 = float(cand["x0"]), float(cand["y0"])
        big20, _ = reader.read_physical_patch(
            cx0, cy0, big20_sz, DATA_CONFIG["high_target_mpp"]
        )
        big10, _ = reader.read_physical_patch(
            cx0, cy0, big10_sz, DATA_CONFIG["mid_target_mpp"]
        )

        c20 = np.ascontiguousarray(big20[pad20 : pad20 + ps, pad20 : pad20 + ps])
        c10 = np.ascontiguousarray(big10[pad10 : pad10 + ps, pad10 : pad10 + ps])
        center_20.append(c20)
        center_10.append(c10)
        center_tab_raw.append(extract_pathology_features(c20))

        for (y20, x20), (y10, x10) in zip(nb_slices_20, nb_slices_10):
            p20_crop = np.ascontiguousarray(big20[y20 : y20 + ps, x20 : x20 + ps])
            p10_crop = np.ascontiguousarray(big10[y10 : y10 + ps, x10 : x10 + ps])
            nb_20.append(p20_crop)
            nb_10.append(p10_crop)
            nb_tab_raw.append(extract_pathology_features(p20_crop))

    center_tab = patch_feature_scaler.transform(
        np.vstack(center_tab_raw).astype(np.float32)
    ).astype(np.float32)
    nb_tab = patch_feature_scaler.transform(
        np.vstack(nb_tab_raw).astype(np.float32)
    ).astype(np.float32)

    (
        c_prob,
        c_logit,
        c_p20,
        c_p10,
        c_arch_min,
        c_arch_max,
        c_arch_diff,
    ) = _run_stage2_gpu_batch(
        np.stack(center_20, axis=0),
        np.stack(center_10, axis=0),
        center_tab,
        stage2_model_temp_pairs,
        use_d4_tta=True,
    )
    (
        nb_prob,
        nb_logit,
        nb_p20,
        nb_p10,
        nb_arch_min,
        nb_arch_max,
        nb_arch_diff,
    ) = _run_stage2_gpu_batch(
        np.stack(nb_20, axis=0),
        np.stack(nb_10, axis=0),
        nb_tab,
        stage2_model_temp_pairs,
        use_d4_tta=False,
    )

    for i, cand in enumerate(cands):
        p_c = float(c_prob[i])
        p_nbs = nb_prob[4 * i : 4 * i + 4]
        all_5 = np.array(
            [p_c, float(p_nbs[0]), float(p_nbs[1]), float(p_nbs[2]), float(p_nbs[3])],
            dtype=np.float32,
        )
        best_nb_idx = int(np.argmax(p_nbs))
        p_best_nb = float(p_nbs[best_nb_idx])

        # Peak-offset refinement when a cardinal probe clearly dominates the heatmap peak
        if p_best_nb > p_c + 0.05 and p_best_nb >= 0.20:
            dx_um, dy_um = nb_offsets_um[best_nb_idx]
            cand["x0"] = float(np.clip(cand["x0"] + dx_um / mpp_x, 0.0, w0 - 1.0))
            cand["y0"] = float(np.clip(cand["y0"] + dy_um / mpp_y, 0.0, h0 - 1.0))
            nb_pos = 4 * i + best_nb_idx
            ver_p = p_best_nb
            ver_l = float(nb_logit[nb_pos])
            ver_p20 = float(nb_p20[nb_pos])
            ver_p10 = float(nb_p10[nb_pos])
            ver_a_min = float(nb_arch_min[nb_pos])
            ver_a_max = float(nb_arch_max[nb_pos])
            ver_a_diff = float(nb_arch_diff[nb_pos])
            raw_m = nb_tab_raw[nb_pos]
        else:
            ver_p = p_c
            ver_l = float(c_logit[i])
            ver_p20 = float(c_p20[i])
            ver_p10 = float(c_p10[i])
            ver_a_min = float(c_arch_min[i])
            ver_a_max = float(c_arch_max[i])
            ver_a_diff = float(c_arch_diff[i])
            raw_m = center_tab_raw[i]

        cand["slide_id"] = slide_id
        cand["ver_fused_prob"] = ver_p
        cand["ver_fused_logit"] = ver_l
        cand["ver_prob_20x"] = ver_p20
        cand["ver_prob_10x"] = ver_p10
        cand["ver_scale_abs_diff"] = abs(ver_p20 - ver_p10)
        cand["ver_scale_prod"] = ver_p20 * ver_p10
        cand["ver_arch_min_prob"] = ver_a_min
        cand["ver_arch_max_prob"] = ver_a_max
        cand["ver_arch_abs_diff"] = ver_a_diff
        cand["ver_neighborhood_max_prob"] = float(np.max(all_5))
        cand["ver_neighborhood_mean_prob"] = float(np.mean(all_5))
        cand["ver_neighborhood_std_prob"] = float(np.std(all_5))
        cand["ver_neighborhood_min_prob"] = float(np.min(all_5))
        cand["ver_center_vs_nb_diff"] = float(p_c - float(np.mean(p_nbs)))
        cand["morph_nuclear_area_frac"] = float(raw_m[_MORPH_IDX_NUC_AREA])
        cand["morph_dark_nuclear_frac"] = float(raw_m[_MORPH_IDX_DARK_NUC])
        cand["morph_nuclear_blob_mean_area"] = float(raw_m[_MORPH_IDX_BLOB_MEAN])
        cand["morph_he_ratio_p90"] = float(raw_m[_MORPH_IDX_HE_P90])
        cand["morph_laplacian_var_h"] = float(raw_m[_MORPH_IDX_LAP_VAR])

    ver_probs_slide = np.array([c["ver_fused_prob"] for c in cands], dtype=np.float32)
    hm_probs_slide = np.array([c["hm_peak_prob"] for c in cands], dtype=np.float32)
    slide_max_ver = float(np.max(ver_probs_slide)) if ver_probs_slide.size > 0 else 1e-4
    slide_max_hm = float(np.max(hm_probs_slide)) if hm_probs_slide.size > 0 else 0.0
    slide_top3_mean_ver = (
        float(np.mean(np.sort(ver_probs_slide)[::-1][:3]))
        if ver_probs_slide.size > 0
        else 0.0
    )
    n_above_thr = float(
        sum(
            1
            for c in cands
            if c["ver_fused_prob"] >= 0.35 and c["hm_peak_prob"] >= 0.15
        )
    )
    coords_um = np.array(
        [[c["x0"] * mpp_x, c["y0"] * mpp_y] for c in cands], dtype=np.float32
    )
    high_ver_mask = ver_probs_slide >= 0.35

    for i, cand in enumerate(cands):
        cand["slide_rel_prob_ratio"] = cand["ver_fused_prob"] / max(slide_max_ver, 1e-4)
        cand["slide_n_candidates_above_thr"] = n_above_thr
        cand["slide_max_hm_prob"] = slide_max_hm
        cand["slide_max_ver_prob"] = slide_max_ver
        cand["slide_top3_mean_ver_prob"] = slide_top3_mean_ver
        if len(cands) > 1:
            dists = np.hypot(
                coords_um[:, 0] - coords_um[i, 0],
                coords_um[:, 1] - coords_um[i, 1],
            )
            dists[i] = np.inf
            nearest_all = float(np.min(dists))
            hv_dists = dists[high_ver_mask]
            nearest_hv = (
                float(np.min(hv_dists))
                if hv_dists.size > 0 and np.isfinite(hv_dists).any()
                else 50000.0
            )
        else:
            nearest_all = 50000.0
            nearest_hv = 50000.0
        cand["slide_nearest_cand_dist_um"] = min(nearest_all, 50000.0)
        cand["slide_nearest_high_ver_dist_um"] = min(nearest_hv, 50000.0)

    return cands


def infer_slide_stage1_only(
    slide_id: str,
    image_uri: str,
    image_size_bytes: int,
    stage1_models: List[nn.Module],
) -> List[dict]:
    """Run Stage-1 scanning & candidate extraction only (used for cached OOF scan)."""
    with S3SlideReader(
        s3_uri=image_uri,
        size_bytes=int(image_size_bytes),
        region=DATA_CONFIG["s3_region"],
        block_size=DATA_CONFIG["block_cache_size"],
        max_blocks=DATA_CONFIG["block_cache_blocks"],
    ) as reader:
        return _extract_stage1_candidates_for_slide(reader, slide_id, stage1_models)


def verify_slide_stage2_only(
    slide_id: str,
    image_uri: str,
    image_size_bytes: int,
    candidates: List[dict],
    stage2_model_temp_pairs: List[Tuple[nn.Module, float]],
) -> List[dict]:
    """Run Stage-2 5-point verification on pre-extracted Stage-1 candidates."""
    if not candidates:
        return []
    with S3SlideReader(
        s3_uri=image_uri,
        size_bytes=int(image_size_bytes),
        region=DATA_CONFIG["s3_region"],
        block_size=DATA_CONFIG["block_cache_size"],
        max_blocks=DATA_CONFIG["block_cache_blocks"],
    ) as reader:
        return _verify_stage2_candidates_for_slide(
            reader, slide_id, candidates, stage2_model_temp_pairs
        )


def infer_slide_candidates(
    slide_id: str,
    image_uri: str,
    image_size_bytes: int,
    stage1_models: List[nn.Module],
    stage2_model_temp_pairs: List[Tuple[nn.Module, float]],
) -> List[dict]:
    """
    End-to-end streaming WSI candidate extraction and dual-scale verification.
    Uses IDENTICAL Stage-1 and Stage-2 logic for OOF train, validation, and test slides.
    """
    with S3SlideReader(
        s3_uri=image_uri,
        size_bytes=int(image_size_bytes),
        region=DATA_CONFIG["s3_region"],
        block_size=DATA_CONFIG["block_cache_size"],
        max_blocks=DATA_CONFIG["block_cache_blocks"],
    ) as reader:
        candidates = _extract_stage1_candidates_for_slide(
            reader, slide_id, stage1_models
        )
        if not candidates:
            return []
        return _verify_stage2_candidates_for_slide(
            reader, slide_id, candidates, stage2_model_temp_pairs
        )


def run_wsi_stage1_batch(
    slides_df: pd.DataFrame,
    stage1_models_fn,
    tag: str,
) -> Dict[str, List[dict]]:
    t0 = time.time()
    results = {}
    rows = [r.to_dict() for _, r in slides_df.iterrows()]
    failed = []
    done = 0

    def _worker(rd: dict):
        sid = rd["slide_id"]
        s1_m = stage1_models_fn(rd)
        return sid, infer_slide_stage1_only(
            slide_id=sid,
            image_uri=rd["image_uri"],
            image_size_bytes=int(rd["image_size_bytes"]),
            stage1_models=s1_m,
        )

    with ThreadPoolExecutor(max_workers=INFER_CONFIG["slide_workers"]) as ex:
        futs = {ex.submit(_worker, rd): rd for rd in rows}
        for fut in as_completed(futs):
            rd = futs[fut]
            try:
                sid, cands = fut.result()
                results[sid] = cands
            except Exception as exc:
                failed.append((rd, str(exc)))
                continue
            done += 1
            if done % 25 == 0 or done == len(rows):
                tot_c = sum(len(v) for v in results.values())
                print(
                    f"[{tag}] Stage-1 scanned {done}/{len(rows)} slides | "
                    f"candidates={tot_c} | {time.time() - t0:.1f}s"
                )

    for rd, _ in failed:
        sid, cands = _worker(rd)
        results[sid] = cands

    return results


def run_wsi_stage2_batch(
    slides_df: pd.DataFrame,
    cached_stage1_cands: Dict[str, List[dict]],
    stage2_pairs_fn,
    tag: str,
) -> Dict[str, List[dict]]:
    t0 = time.time()
    results = {}
    rows = [r.to_dict() for _, r in slides_df.iterrows()]
    failed = []
    done = 0

    def _worker(rd: dict):
        sid = rd["slide_id"]
        s2_p = stage2_pairs_fn(rd)
        return sid, verify_slide_stage2_only(
            slide_id=sid,
            image_uri=rd["image_uri"],
            image_size_bytes=int(rd["image_size_bytes"]),
            candidates=cached_stage1_cands.get(sid, []),
            stage2_model_temp_pairs=s2_p,
        )

    with ThreadPoolExecutor(max_workers=INFER_CONFIG["slide_workers"]) as ex:
        futs = {ex.submit(_worker, rd): rd for rd in rows}
        for fut in as_completed(futs):
            rd = futs[fut]
            try:
                sid, cands = fut.result()
                results[sid] = cands
            except Exception as exc:
                failed.append((rd, str(exc)))
                continue
            done += 1
            if done % 25 == 0 or done == len(rows):
                tot_c = sum(len(v) for v in results.values())
                print(
                    f"[{tag}] Stage-2 verified {done}/{len(rows)} slides | "
                    f"candidates={tot_c} | {time.time() - t0:.1f}s"
                )

    for rd, _ in failed:
        sid, cands = _worker(rd)
        results[sid] = cands

    return results


def run_wsi_inference_batch(
    slides_df: pd.DataFrame,
    stage1_models_fn,
    stage2_pairs_fn,
    tag: str,
) -> Dict[str, List[dict]]:
    t0 = time.time()
    results = {}
    rows = [r.to_dict() for _, r in slides_df.iterrows()]
    failed = []
    done = 0

    def _worker(rd: dict):
        sid = rd["slide_id"]
        s1_m = stage1_models_fn(rd)
        s2_p = stage2_pairs_fn(rd)
        return sid, infer_slide_candidates(
            slide_id=sid,
            image_uri=rd["image_uri"],
            image_size_bytes=int(rd["image_size_bytes"]),
            stage1_models=s1_m,
            stage2_model_temp_pairs=s2_p,
        )

    with ThreadPoolExecutor(max_workers=INFER_CONFIG["slide_workers"]) as ex:
        futs = {ex.submit(_worker, rd): rd for rd in rows}
        for fut in as_completed(futs):
            rd = futs[fut]
            try:
                sid, cands = fut.result()
                results[sid] = cands
            except Exception as exc:
                failed.append((rd, str(exc)))
                continue
            done += 1
            if done % 25 == 0 or done == len(rows):
                tot_c = sum(len(v) for v in results.values())
                print(
                    f"[{tag}] Inferred {done}/{len(rows)} slides | "
                    f"candidates={tot_c} | {time.time() - t0:.1f}s"
                )

    for rd, _ in failed:
        sid, cands = _worker(rd)
        results[sid] = cands

    return results


# ==============================================================================
# 21. OOF STAGE-1 SCAN -> FOLD-ISOLATED HARD-NEG MINING -> STAGE 2 -> STAGE 3
# ==============================================================================
oof_slides_df = (
    train_df[train_df["cv_fold"].isin(TRAIN_CONFIG["oof_folds"])]
    .copy()
    .reset_index(drop=True)
)
oof_slide_info = {r["slide_id"]: r.to_dict() for _, r in oof_slides_df.iterrows()}


def _match_candidate_to_train_lesion(
    x0: float, y0: float, slide_id: str, tol_um: float = 75.0
) -> int:
    ann = train_annotations.get(slide_id)
    if ann is None:
        return -1
    t_polys = ann["tumor_polys"]
    e_polys = ann["exclusion_polys"]
    if not t_polys:
        return -1

    meta = slide_metadata[slide_id]
    mpp = 0.5 * (float(meta["mpp_x"]) + float(meta["mpp_y"]))
    tol_px = tol_um / max(mpp, 1e-4)

    for e_poly in e_polys:
        arr = np.asarray(e_poly, dtype=np.float32)
        if (
            x0 < arr[:, 0].min()
            or x0 > arr[:, 0].max()
            or y0 < arr[:, 1].min()
            or y0 > arr[:, 1].max()
        ):
            continue
        if (
            cv2.pointPolygonTest(arr.reshape(-1, 1, 2), (float(x0), float(y0)), True)
            > 0.0
        ):
            return -1

    best_idx = -1
    best_dist = -1e9
    for idx, t_poly in enumerate(t_polys):
        arr = np.asarray(t_poly, dtype=np.float32)
        if (
            x0 < arr[:, 0].min() - tol_px
            or x0 > arr[:, 0].max() + tol_px
            or y0 < arr[:, 1].min() - tol_px
            or y0 > arr[:, 1].max() + tol_px
        ):
            continue
        signed_d = float(
            cv2.pointPolygonTest(arr.reshape(-1, 1, 2), (float(x0), float(y0)), True)
        )
        if signed_d >= -tol_px and signed_d > best_dist:
            best_dist = signed_d
            best_idx = idx
    return best_idx


print(
    f"[OOF Stage 1] Scanning {len(oof_slides_df)} unseen train slides "
    f"(folds {TRAIN_CONFIG['oof_folds']}) with fold-isolated heterogeneous Stage 1 ensemble..."
)
oof_stage1_candidates = run_wsi_stage1_batch(
    slides_df=oof_slides_df,
    stage1_models_fn=lambda rd: STAGE1_FOLD_MODELS[int(rd["cv_fold"])],
    tag="OOF-Stage1",
)
with open(os.path.join(WORKING_DIR, "oof_stage1_candidates.pkl"), "wb") as _f:
    pickle.dump(oof_stage1_candidates, _f)

# Mine real Stage-1 false positives strictly from normal & complete OOF slides
hn_buffer_um = float(TRAIN_CONFIG["hard_neg_tumor_buffer_um"])
hn_max_per_slide = int(TRAIN_CONFIG["hard_neg_max_per_slide"])
hn_target_per_fold = int(
    math.ceil(
        TRAIN_CONFIG["hard_neg_target_total"]
        / max(len(TRAIN_CONFIG["oof_folds"]), 1)
    )
)

hn_plan_by_slide: Dict[str, List[Tuple[float, float, float]]] = {}
for fold_idx in TRAIN_CONFIG["oof_folds"]:
    fold_pool = []
    fold_sids = oof_slides_df[oof_slides_df["cv_fold"] == fold_idx]["slide_id"].tolist()
    for sid in fold_sids:
        s_info = oof_slide_info[sid]
        ann_stat = str(s_info["annotation_status"])
        if ann_stat == "partial":
            continue
        s_lbl = int(s_info["label"])
        cands_sorted = sorted(
            oof_stage1_candidates.get(sid, []),
            key=lambda c: float(c["hm_peak_prob"]),
            reverse=True,
        )
        slide_kept = 0
        for cand in cands_sorted:
            if slide_kept >= hn_max_per_slide:
                break
            cx0, cy0 = float(cand["x0"]), float(cand["y0"])
            if s_lbl == 1:
                if (
                    _match_candidate_to_train_lesion(cx0, cy0, sid, tol_um=hn_buffer_um)
                    >= 0
                ):
                    continue
            fold_pool.append((float(cand["hm_peak_prob"]), sid, cx0, cy0))
            slide_kept += 1

    fold_pool.sort(key=lambda t: t[0], reverse=True)
    for score_p, sid, cx0, cy0 in fold_pool[:hn_target_per_fold]:
        hn_plan_by_slide.setdefault(sid, []).append((cx0, cy0, score_p))

HARD_NEG_20X_BIN = os.path.join(PATCH_BANK_DIR, "hard_neg_20x.bin")
HARD_NEG_20X_IDX = os.path.join(PATCH_BANK_DIR, "hard_neg_20x_idx.npy")
HARD_NEG_10X_BIN = os.path.join(PATCH_BANK_DIR, "hard_neg_10x.bin")
HARD_NEG_10X_IDX = os.path.join(PATCH_BANK_DIR, "hard_neg_10x_idx.npy")


def _extract_hard_neg_for_slide(sid: str) -> List[dict]:
    s_info = oof_slide_info[sid]
    pts = hn_plan_by_slide.get(sid, [])
    if not pts:
        return []
    recs = []
    with S3SlideReader(
        s3_uri=s_info["image_uri"],
        size_bytes=int(s_info["image_size_bytes"]),
        region=DATA_CONFIG["s3_region"],
        block_size=DATA_CONFIG["block_cache_size"],
        max_blocks=DATA_CONFIG["block_cache_blocks"],
    ) as reader:
        for cx0, cy0, _ in pts:
            rgb20, _ = reader.read_physical_patch(
                cx0, cy0, DATA_CONFIG["dual_patch_size"], DATA_CONFIG["high_target_mpp"]
            )
            gray20 = cv2.cvtColor(rgb20, cv2.COLOR_RGB2GRAY)
            tissue_cov20 = float(((gray20 < 228) & (gray20 > 15)).mean())
            if tissue_cov20 < 0.04:
                continue
            rgb10, _ = reader.read_physical_patch(
                cx0, cy0, DATA_CONFIG["dual_patch_size"], DATA_CONFIG["mid_target_mpp"]
            )
            feats_20 = extract_pathology_features(rgb20)
            recs.append(
                {
                    "rgb20_bytes": encode_rgb_jpeg(rgb20, DATA_CONFIG["jpeg_quality"]),
                    "rgb10_bytes": encode_rgb_jpeg(rgb10, DATA_CONFIG["jpeg_quality"]),
                    "features": feats_20,
                    "meta": {
                        "slide_id": sid,
                        "cv_fold": int(s_info["cv_fold"]),
                        "center_id": int(s_info["center_id"]),
                        "slide_label": int(s_info["label"]),
                        "annotation_status": str(s_info["annotation_status"]),
                        "tumor_type": str(s_info["tumor_type"]),
                        "sample_type": "mined_stage1_fp",
                        "center_x0": round(float(cx0), 2),
                        "center_y0": round(float(cy0), 2),
                        "patch_label": 0,
                        "tissue_cov": round(tissue_cov20, 4),
                        "source_bank": 1,
                    },
                }
            )
    return recs


t_hn = time.time()
hn_20x_writer = IndexedBlobWriter(HARD_NEG_20X_BIN, HARD_NEG_20X_IDX)
hn_10x_writer = IndexedBlobWriter(HARD_NEG_10X_BIN, HARD_NEG_10X_IDX)
hn_meta_rows = []
hn_features_list = []
hn_failed = []

with ThreadPoolExecutor(max_workers=INFER_CONFIG["slide_workers"]) as ex:
    futs = {
        ex.submit(_extract_hard_neg_for_slide, sid): sid
        for sid in sorted(hn_plan_by_slide.keys())
    }
    for fut in as_completed(futs):
        sid = futs[fut]
        try:
            recs = fut.result()
        except Exception as exc:
            hn_failed.append((sid, str(exc)))
            continue
        for rec in recs:
            idx_a = hn_20x_writer.append_bytes(rec["rgb20_bytes"])
            idx_b = hn_10x_writer.append_bytes(rec["rgb10_bytes"])
            assert idx_a == idx_b
            rec["meta"]["blob_idx"] = idx_a
            rec["meta"]["orig_row"] = len(hn_features_list)
            hn_meta_rows.append(rec["meta"])
            hn_features_list.append(rec["features"])

for sid, _ in hn_failed:
    for rec in _extract_hard_neg_for_slide(sid):
        idx_a = hn_20x_writer.append_bytes(rec["rgb20_bytes"])
        idx_b = hn_10x_writer.append_bytes(rec["rgb10_bytes"])
        rec["meta"]["blob_idx"] = idx_a
        rec["meta"]["orig_row"] = len(hn_features_list)
        hn_meta_rows.append(rec["meta"])
        hn_features_list.append(rec["features"])

hn_20x_writer.close()
hn_10x_writer.close()

if hn_meta_rows:
    hard_neg_df = pd.DataFrame(hn_meta_rows)
    hard_neg_features_scaled = patch_feature_scaler.transform(
        np.vstack(hn_features_list).astype(np.float32)
    ).astype(np.float32)
    hn_20x_paths = (HARD_NEG_20X_BIN, HARD_NEG_20X_IDX)
    hn_10x_paths = (HARD_NEG_10X_BIN, HARD_NEG_10X_IDX)
    assert set(hard_neg_df["slide_id"]).issubset(set(oof_slides_df["slide_id"]))
    assert set(hard_neg_df["slide_id"]).isdisjoint(set(val_df["slide_id"]))
    assert (hard_neg_df["annotation_status"] != "partial").all()
else:
    hard_neg_df = None
    hard_neg_features_scaled = None
    hn_20x_paths = None
    hn_10x_paths = None

print(
    f"[Hard-Neg Mining] Mined {len(hn_meta_rows)} Stage-1 OOF false-positive patches "
    f"across {len(hn_plan_by_slide)} slides in {time.time() - t_hn:.1f}s "
    f"(F0={int((hard_neg_df['cv_fold']==0).sum()) if hard_neg_df is not None else 0}, "
    f"F1={int((hard_neg_df['cv_fold']==1).sum()) if hard_neg_df is not None else 0})"
)

# Offload Stage 1 models to CPU during Stage 2 training
for fold_models in STAGE1_FOLD_MODELS.values():
    for m_s1 in fold_models:
        m_s1.cpu()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
gc.collect()

# Train heterogeneous dual-architecture Stage 2 ensemble across oof_folds [0, 1] (4 models total)
stage2_ckpts = {}
stage2_temps = {}
STAGE2_FOLD_MODELS = {f: [] for f in TRAIN_CONFIG["oof_folds"]}
s2_pairs_cfg = list(TRAIN_CONFIG["stage2_backbone_pairs"])


def _s2_arch_tag(b20: str, b10: str) -> str:
    return (
        "convnext_tiny_seresnext50"
        if "convnext" in b20.lower()
        else "densenet121_resnet34d"
    )


for fold_idx in TRAIN_CONFIG["oof_folds"]:
    for p_idx, (b20, b10) in enumerate(s2_pairs_cfg):
        arch_tag = _s2_arch_tag(b20, b10)
        if (
            fold_idx == 0
            and p_idx == 0
            and b20 == MODEL_CONFIG["stage2"]["backbone_20x"]
            and b10 == MODEL_CONFIG["stage2"]["backbone_10x"]
        ):
            stage2_model.to(DEVICE)
            s2_opt = build_differential_adamw(
                model=stage2_model,
                backbone_prefixes=("enc_20x.", "enc_10x."),
                backbone_lr=MODEL_CONFIG["stage2"]["backbone_lr"],
                head_lr=MODEL_CONFIG["stage2"]["head_lr"],
                weight_decay=MODEL_CONFIG["stage2"]["weight_decay"],
            )
            ckpt, temp = train_stage2_fold(
                dev_fold=fold_idx,
                model=stage2_model,
                criterion=stage2_criterion,
                optimizer=s2_opt,
                hard_neg_df=hard_neg_df,
                hard_neg_features_scaled=hard_neg_features_scaled,
                hard_neg_20x_paths=hn_20x_paths,
                hard_neg_10x_paths=hn_10x_paths,
                arch_tag=arch_tag,
            )
            m_s2 = stage2_model
            m_s2.cpu()
            del s2_opt
        else:
            m_s2, c_s2, s2_opt = build_stage2_components(
                pretrained=MODEL_CONFIG["stage2"]["pretrained"],
                device=DEVICE,
                backbone_20x=b20,
                backbone_10x=b10,
            )
            ckpt, temp = train_stage2_fold(
                dev_fold=fold_idx,
                model=m_s2,
                criterion=c_s2,
                optimizer=s2_opt,
                hard_neg_df=hard_neg_df,
                hard_neg_features_scaled=hard_neg_features_scaled,
                hard_neg_20x_paths=hn_20x_paths,
                hard_neg_10x_paths=hn_10x_paths,
                arch_tag=arch_tag,
            )
            m_s2.cpu()
            del s2_opt, c_s2

        stage2_ckpts[(arch_tag, fold_idx)] = ckpt
        stage2_temps[(arch_tag, fold_idx)] = temp
        STAGE2_FOLD_MODELS[fold_idx].append((m_s2, temp, arch_tag))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

# Load all 4 best calibrated Stage 2 checkpoints onto GPU in eval mode
for fold_idx in TRAIN_CONFIG["oof_folds"]:
    loaded_s2 = []
    for m_s2, temp, arch_tag in STAGE2_FOLD_MODELS[fold_idx]:
        ckpt_path = stage2_ckpts[(arch_tag, fold_idx)]
        m_s2.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
        m_s2.to(DEVICE).eval()
        loaded_s2.append((m_s2, temp, arch_tag))
    STAGE2_FOLD_MODELS[fold_idx] = loaded_s2

temp_summary = ", ".join(
    f"{k[0]}@F{k[1]}={v:.3f}" for k, v in sorted(stage2_temps.items())
)
print(
    f"[Stage 2 Training Complete] {sum(len(v) for v in STAGE2_FOLD_MODELS.values())}-model "
    f"heterogeneous verifier ready | Temps: {temp_summary}"
)

# Score cached OOF Stage-1 candidates with strictly out-of-fold dual-arch Stage 2 verifiers
print(
    f"[Stage 3 OOF] Verifying cached Stage-1 OOF candidates across "
    f"{len(oof_slides_df)} slides with fold-isolated dual-architecture Stage 2 verifiers..."
)
oof_slide_candidates = run_wsi_stage2_batch(
    slides_df=oof_slides_df,
    cached_stage1_cands=oof_stage1_candidates,
    stage2_pairs_fn=lambda rd: STAGE2_FOLD_MODELS[int(rd["cv_fold"])],
    tag="OOF-Stage2",
)

lesion_class_lookup = {}
for sid, ann in train_annotations.items():
    for les in ann["lesions"]:
        lesion_class_lookup[(sid, int(les["poly_idx"]))] = str(les["lesion_class"])

oof_rows = []
for sid, cands in oof_slide_candidates.items():
    s_info = oof_slide_info[sid]
    s_lbl = int(s_info["label"])
    ann_stat = str(s_info["annotation_status"])
    for cand in cands:
        if s_lbl == 0:
            y_cand = 0
            les_idx = -1
            les_cls = "neg"
        else:
            les_idx = _match_candidate_to_train_lesion(
                cand["x0"], cand["y0"], sid, tol_um=75.0
            )
            if les_idx >= 0:
                y_cand = 1
                les_cls = lesion_class_lookup.get((sid, int(les_idx)), "macro")
            elif ann_stat == "partial":
                continue
            else:
                y_cand = 0
                les_cls = "neg"

        row_rec = dict(cand)
        row_rec["target"] = y_cand
        row_rec["lesion_idx"] = les_idx
        row_rec["lesion_class"] = les_cls
        row_rec["slide_label"] = s_lbl
        row_rec["annotation_status"] = ann_stat
        oof_rows.append(row_rec)

oof_cand_df = pd.DataFrame(oof_rows)
X_oof = oof_cand_df[LESION_RERANKER_FEATURES].to_numpy(dtype=np.float32)
y_oof = oof_cand_df["target"].to_numpy(dtype=np.int32)
groups_oof = oof_cand_df["slide_id"].to_numpy()

# Compute lesion-balanced positive weights (inverse lesion count * class multiplier)
# and Stage-1 hard-negative weights (1 + 2 * hm_peak_prob)
lesion_counts = {}
for sid, y_c, l_idx in zip(
    oof_cand_df["slide_id"], oof_cand_df["target"], oof_cand_df["lesion_idx"]
):
    if int(y_c) == 1 and int(l_idx) >= 0:
        key = (sid, int(l_idx))
        lesion_counts[key] = lesion_counts.get(key, 0) + 1

lesion_mult_map = {"micro": 1.5, "macro": 1.0, "itc": 0.25}
raw_sw_oof = np.ones(len(oof_cand_df), dtype=np.float32)
for i_row, (sid, y_c, l_idx, l_cls, hm_p) in enumerate(
    zip(
        oof_cand_df["slide_id"],
        oof_cand_df["target"],
        oof_cand_df["lesion_idx"],
        oof_cand_df["lesion_class"],
        oof_cand_df["hm_peak_prob"],
    )
):
    if int(y_c) == 1:
        cnt_l = max(lesion_counts.get((sid, int(l_idx)), 1), 1)
        raw_sw_oof[i_row] = float(lesion_mult_map.get(str(l_cls), 1.0)) / float(cnt_l)
    else:
        raw_sw_oof[i_row] = 1.0 + 2.0 * float(np.clip(hm_p, 0.0, 1.0))

n_pos_oof = int((y_oof == 1).sum())
n_neg_oof = int((y_oof == 0).sum())
print(
    f"[Stage 3] OOF candidate dataset ready: total={len(oof_cand_df)} "
    f"(pos={n_pos_oof}, neg={n_neg_oof}) across {oof_cand_df['slide_id'].nunique()} slides"
)

oof_lgb_preds = np.zeros(len(oof_cand_df), dtype=np.float32)
stage3_reranker.models.clear()
stage3_reranker.is_fitted = False

n_gkf = min(TRAIN_CONFIG["reranker_n_folds"], int(oof_cand_df["slide_id"].nunique()))
gkf = GroupKFold(n_splits=n_gkf)

for f_idx, (tr_idx, va_idx) in enumerate(gkf.split(X_oof, y_oof, groups=groups_oof)):
    tr_sw = raw_sw_oof[tr_idx].copy()
    tr_y = y_oof[tr_idx]
    pos_m = tr_y == 1
    neg_m = tr_y == 0
    if pos_m.any():
        tr_sw[pos_m] /= max(float(tr_sw[pos_m].mean()), 1e-6)
    if neg_m.any():
        tr_sw[neg_m] /= max(float(tr_sw[neg_m].mean()), 1e-6)

    clf = stage3_reranker.fit_fold(
        X_train=X_oof[tr_idx],
        y_train=tr_y,
        X_val=X_oof[va_idx],
        y_val=y_oof[va_idx],
        sample_weight=tr_sw,
        early_stopping_rounds=40,
        fold_seed_offset=f_idx * 17,
    )
    oof_lgb_preds[va_idx] = np.clip(
        clf.predict_proba(stage3_reranker._prepare_matrix(X_oof[va_idx]))[:, 1],
        1e-6,
        1.0 - 1e-6,
    )

stage3_reranker.save(os.path.join(WORKING_DIR, "stage3_reranker.pkl"))
oof_cand_df["lgb_oof_prob"] = oof_lgb_preds

if len(np.unique(y_oof)) > 1:
    oof_lgb_auc = float(roc_auc_score(y_oof, oof_lgb_preds))
    oof_ver_auc = float(roc_auc_score(y_oof, oof_cand_df["ver_fused_prob"].to_numpy()))
    oof_hm_auc = float(roc_auc_score(y_oof, oof_cand_df["hm_peak_prob"].to_numpy()))
else:
    oof_lgb_auc = oof_ver_auc = oof_hm_auc = 0.5

print(
    f"[Stage 3] 5-fold OOF Candidate AUROC | "
    f"Stage1_HM={oof_hm_auc:.4f} | Stage2_Ver={oof_ver_auc:.4f} | "
    f"Stage3_LGBM={oof_lgb_auc:.4f}"
)


# ==============================================================================
# 22. OOF FROC BLEND & TOPOGRAPHIC VALLEY-AWARE NMS CALIBRATION (OOF TRAIN ONLY)
# ==============================================================================
def _prob_to_logit(p: float, eps: float = 1e-6) -> float:
    p_c = min(max(float(p), eps), 1.0 - eps)
    return math.log(p_c / (1.0 - p_c))


def _combine_stage_scores(
    p_lgb: float,
    p_ver: float,
    z_ver: float,
    p_hm: float,
    blend_weights: Tuple[float, float, float],
    blend_mode: str = "prob",
) -> float:
    w_lgb, w_ver, w_hm = blend_weights
    if blend_mode == "logit":
        z_lgb = float(np.clip(_prob_to_logit(p_lgb, eps=1e-6), -12.0, 12.0))
        z_v = float(np.clip(z_ver, -12.0, 12.0))
        z_h = float(np.clip(_prob_to_logit(p_hm, eps=1e-4), -9.0, 9.0))
        z_comb = float(np.clip(w_lgb * z_lgb + w_ver * z_v + w_hm * z_h, -14.0, 14.0))
        return 1.0 / (1.0 + math.exp(-z_comb))
    return float(
        np.clip(w_lgb * p_lgb + w_ver * p_ver + w_hm * (p_hm * p_ver), 0.0, 1.0)
    )


def apply_spatial_nms(
    scored_cands: List[Tuple],
    mpp_x: float,
    mpp_y: float,
    width0: int,
    height0: int,
    nms_radius_um: float,
    min_conf: float,
    max_dets: int,
    same_comp_nms_radius_um: float = 0.0,
    valley_ratio_thr: float = 0.60,
) -> List[List]:
    """
    Spatial + topographic valley-aware NMS.
    Always suppresses candidates within `nms_radius_um`. When `same_comp_nms_radius_um`
    > `nms_radius_um`, also suppresses weaker peaks in the SAME connected component
    within `same_comp_nms_radius_um` whose heatmap valley ratio >= `valley_ratio_thr`.
    """
    ordered = sorted(scored_cands, key=lambda t: t[0], reverse=True)
    kept = []
    kept_meta = []
    use_valley = same_comp_nms_radius_um > nms_radius_um

    for item in ordered:
        p = float(item[0])
        x0 = float(item[1])
        y0 = float(item[2])
        if len(item) >= 6:
            c_idx = int(item[3])
            comp_id = int(item[4])
            valleys = item[5] if isinstance(item[5], dict) else {}
        else:
            c_idx = -1
            comp_id = -1
            valleys = {}

        if p < min_conf or not math.isfinite(p):
            continue
        xu, yu = x0 * mpp_x, y0 * mpp_y

        suppressed = False
        for kxu, kyu, k_idx, k_comp_id in kept_meta:
            dist_um = math.hypot(xu - kxu, yu - kyu)
            if dist_um < nms_radius_um:
                suppressed = True
                break
            if (
                use_valley
                and comp_id >= 0
                and comp_id == k_comp_id
                and dist_um < same_comp_nms_radius_um
            ):
                v_ratio = float(valleys.get(k_idx, 0.0))
                if v_ratio >= valley_ratio_thr:
                    suppressed = True
                    break
        if suppressed:
            continue

        xi = int(np.clip(round(x0), 0, width0 - 1))
        yi = int(np.clip(round(y0), 0, height0 - 1))
        pf = round(float(np.clip(p, 0.0, 1.0)), 8)
        kept.append([pf, xi, yi])
        kept_meta.append((xu, yu, c_idx, comp_id))
        if len(kept) >= max_dets:
            break
    return kept


# Precompute OOF evaluation structures once for fast, exact FROC proxy grid search
_oof_eval_slides = oof_slides_df[oof_slides_df["annotation_status"] != "partial"][
    "slide_id"
].tolist()
_oof_eval_slide_set = set(_oof_eval_slides)
_oof_total_non_itc = 0
_oof_lesion_is_itc = {}
for _sid in _oof_eval_slides:
    _ann = train_annotations.get(_sid)
    if _ann is None:
        continue
    for _les in _ann["lesions"]:
        _is_itc = _les["lesion_class"] == "itc"
        _oof_lesion_is_itc[(_sid, int(_les["poly_idx"]))] = _is_itc
        if not _is_itc:
            _oof_total_non_itc += 1

_oof_precomp_by_slide: Dict[str, List[dict]] = {_sid: [] for _sid in _oof_eval_slides}
for _, _r in oof_cand_df.iterrows():
    _sid = _r["slide_id"]
    if _sid not in _oof_eval_slide_set:
        continue
    _meta = slide_metadata[_sid]
    _xi = int(np.clip(round(float(_r["x0"])), 0, int(_meta["width0"]) - 1))
    _yi = int(np.clip(round(float(_r["y0"])), 0, int(_meta["height0"]) - 1))
    _s_lbl = int(oof_slide_info[_sid]["label"])
    _l_idx = (
        _match_candidate_to_train_lesion(float(_xi), float(_yi), _sid, tol_um=75.0)
        if _s_lbl == 1
        else -1
    )
    _oof_precomp_by_slide[_sid].append(
        {
            "x0": float(_r["x0"]),
            "y0": float(_r["y0"]),
            "xi": _xi,
            "yi": _yi,
            "cand_idx": int(_r["cand_idx"]),
            "component_id": int(_r["component_id"]),
            "same_comp_valleys": _r["same_comp_valleys"],
            "lgb_oof_prob": float(_r["lgb_oof_prob"]),
            "ver_fused_prob": float(_r["ver_fused_prob"]),
            "ver_fused_logit": float(_r["ver_fused_logit"]),
            "hm_peak_prob": float(_r["hm_peak_prob"]),
            "lesion_idx": int(_l_idx),
        }
    )


def _compute_oof_froc_proxy(
    blend_w_lgb: float,
    blend_w_ver: float,
    blend_w_hm: float,
    nms_radius_um: float,
    blend_mode: str = "prob",
    same_comp_nms_radius_um: float = 0.0,
    valley_ratio_thr: float = 0.60,
) -> float:
    if not _oof_eval_slides or _oof_total_non_itc == 0:
        return 0.0

    blend_weights = (blend_w_lgb, blend_w_ver, blend_w_hm)
    fp_probs = []
    lesion_best_prob = {}

    for sid in _oof_eval_slides:
        meta = slide_metadata[sid]
        recs = _oof_precomp_by_slide.get(sid, [])
        if not recs:
            continue
        scored_list = []
        coord_to_lidx = {}
        for rec in recs:
            p_comb = _combine_stage_scores(
                p_lgb=rec["lgb_oof_prob"],
                p_ver=rec["ver_fused_prob"],
                z_ver=rec["ver_fused_logit"],
                p_hm=rec["hm_peak_prob"],
                blend_weights=blend_weights,
                blend_mode=blend_mode,
            )
            scored_list.append(
                (
                    p_comb,
                    rec["x0"],
                    rec["y0"],
                    rec["cand_idx"],
                    rec["component_id"],
                    rec["same_comp_valleys"],
                )
            )
            coord_to_lidx[(rec["xi"], rec["yi"])] = rec["lesion_idx"]

        dets = apply_spatial_nms(
            scored_list,
            mpp_x=meta["mpp_x"],
            mpp_y=meta["mpp_y"],
            width0=meta["width0"],
            height0=meta["height0"],
            nms_radius_um=nms_radius_um,
            min_conf=INFER_CONFIG["min_final_conf"],
            max_dets=INFER_CONFIG["max_dets_per_slide"],
            same_comp_nms_radius_um=same_comp_nms_radius_um,
            valley_ratio_thr=valley_ratio_thr,
        )
        s_lbl = int(oof_slide_info[sid]["label"])
        for p, xi, yi in dets:
            if s_lbl == 0:
                fp_probs.append(p)
            else:
                l_idx = coord_to_lidx.get((xi, yi), -1)
                if l_idx >= 0:
                    if not _oof_lesion_is_itc.get((sid, l_idx), False):
                        key = (sid, l_idx)
                        if key not in lesion_best_prob or p > lesion_best_prob[key]:
                            lesion_best_prob[key] = p
                else:
                    fp_probs.append(p)

    n_slides = float(len(_oof_eval_slides))
    tp_arr = np.array(list(lesion_best_prob.values()), dtype=np.float64)
    fp_arr = np.array(fp_probs, dtype=np.float64)

    all_thrs = np.unique(np.concatenate([tp_arr, fp_arr, np.array([0.0, 1.0 + 1e-6])]))[
        ::-1
    ]
    fpi = np.array(
        [(fp_arr >= t).sum() / n_slides for t in all_thrs], dtype=np.float64
    )
    sens = np.array(
        [(tp_arr >= t).sum() / float(_oof_total_non_itc) for t in all_thrs],
        dtype=np.float64,
    )

    uniq_fpi = []
    uniq_sens = []
    for f_val, s_val in zip(fpi, sens):
        if uniq_fpi and abs(f_val - uniq_fpi[-1]) < 1e-12:
            uniq_sens[-1] = max(uniq_sens[-1], s_val)
        else:
            uniq_fpi.append(f_val)
            uniq_sens.append(s_val)

    eval_fpis = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    interp_sens = np.interp(eval_fpis, uniq_fpi, uniq_sens)
    return float(np.mean(interp_sens))


blend_modes = ["prob", "logit"]
blend_grid = [
    (0.65, 0.25, 0.10),
    (0.55, 0.30, 0.15),
    (0.50, 0.35, 0.15),
    (0.45, 0.40, 0.15),
    (0.75, 0.15, 0.10),
    (0.35, 0.45, 0.20),
    (0.85, 0.15, 0.00),
    (0.00, 0.70, 0.30),
]
nms_configs = [(r, 0.0, 1.0) for r in (80.0, 110.0, 140.0, 180.0)]
for r in (80.0, 110.0, 140.0):
    for sc_r in (500.0, 1000.0, 1800.0):
        for v_thr in (0.45, 0.60, 0.75):
            nms_configs.append((r, sc_r, v_thr))

best_oof_froc = -1.0
best_blend_mode = "logit"
best_blend = (0.55, 0.30, 0.15)
best_nms_radius_um = float(INFER_CONFIG["nms_radius_um"])
best_same_comp_nms_radius_um = float(INFER_CONFIG["same_comp_nms_radius_um"])
best_valley_ratio_thr = float(INFER_CONFIG["valley_ratio_thr"])

for b_mode in blend_modes:
    for w_lgb, w_ver, w_hm in blend_grid:
        for nms_r, sc_r, v_thr in nms_configs:
            score_oof = _compute_oof_froc_proxy(
                w_lgb,
                w_ver,
                w_hm,
                nms_r,
                blend_mode=b_mode,
                same_comp_nms_radius_um=sc_r,
                valley_ratio_thr=v_thr,
            )
            if score_oof > best_oof_froc:
                best_oof_froc = score_oof
                best_blend_mode = b_mode
                best_blend = (w_lgb, w_ver, w_hm)
                best_nms_radius_um = float(nms_r)
                best_same_comp_nms_radius_um = float(sc_r)
                best_valley_ratio_thr = float(v_thr)

postproc_config = {
    "blend_mode": best_blend_mode,
    "blend_weights": {
        "lgb": best_blend[0],
        "ver": best_blend[1],
        "hm_x_ver": best_blend[2],
    },
    "nms_radius_um": best_nms_radius_um,
    "same_comp_nms_radius_um": best_same_comp_nms_radius_um,
    "valley_ratio_thr": best_valley_ratio_thr,
    "min_final_conf": float(INFER_CONFIG["min_final_conf"]),
    "max_dets_per_slide": int(INFER_CONFIG["max_dets_per_slide"]),
    "oof_proxy_froc": round(best_oof_froc, 6),
}
with open(os.path.join(WORKING_DIR, "postproc_config.json"), "w") as f:
    json.dump(postproc_config, f, indent=2)

print(
    f"[OOF Calibration] Best OOF proxy FROC={best_oof_froc:.4f} | "
    f"mode={best_blend_mode} | "
    f"blend=(lgb={best_blend[0]:.2f}, ver={best_blend[1]:.2f}, hm={best_blend[2]:.2f}) | "
    f"nms_r={best_nms_radius_um:.1f}, same_comp_r={best_same_comp_nms_radius_um:.1f}, "
    f"valley_thr={best_valley_ratio_thr:.2f}"
)


# ==============================================================================
# 23. SHARED DETECTION SCORING & CSV WRITER (IDENTICAL FOR VALIDATION & TEST)
# ==============================================================================
def score_slide_candidates_to_detections(
    slide_id: str,
    cands: List[dict],
    reranker: LesionTopologyGBDTReranker,
    blend_weights: Tuple[float, float, float],
    nms_radius_um: float,
    blend_mode: str = "prob",
    same_comp_nms_radius_um: float = 0.0,
    valley_ratio_thr: float = 0.60,
) -> List[List]:
    """Convert raw multi-stage slide candidates into final calibrated [p, x, y] detections."""
    if not cands:
        return []
    X_c = np.array(
        [[float(c[feat]) for feat in LESION_RERANKER_FEATURES] for c in cands],
        dtype=np.float32,
    )
    p_lgb_arr = reranker.predict_proba(X_c)

    scored = []
    for cand, p_lgb in zip(cands, p_lgb_arr):
        p_comb = _combine_stage_scores(
            p_lgb=float(p_lgb),
            p_ver=float(cand["ver_fused_prob"]),
            z_ver=float(cand["ver_fused_logit"]),
            p_hm=float(cand["hm_peak_prob"]),
            blend_weights=blend_weights,
            blend_mode=blend_mode,
        )
        scored.append(
            (
                p_comb,
                float(cand["x0"]),
                float(cand["y0"]),
                int(cand.get("cand_idx", -1)),
                int(cand.get("component_id", -1)),
                cand.get("same_comp_valleys", {}),
            )
        )

    meta = slide_metadata[slide_id]
    return apply_spatial_nms(
        scored_cands=scored,
        mpp_x=meta["mpp_x"],
        mpp_y=meta["mpp_y"],
        width0=meta["width0"],
        height0=meta["height0"],
        nms_radius_um=nms_radius_um,
        min_conf=INFER_CONFIG["min_final_conf"],
        max_dets=INFER_CONFIG["max_dets_per_slide"],
        same_comp_nms_radius_um=same_comp_nms_radius_um,
        valley_ratio_thr=valley_ratio_thr,
    )


def write_detections_csv(
    slide_ids: List[str],
    dets_by_slide: Dict[str, List[List]],
    out_path: str,
) -> None:
    """Write submission-formatted CSV with exact quoting via csv.writer + json.dumps."""
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["slide_id", "detections"])
        for sid in slide_ids:
            dets = dets_by_slide.get(sid, [])
            writer.writerow([sid, json.dumps(dets, separators=(",", ":"))])


def verify_detections_csv(csv_path: str, expected_slide_ids: List[str]) -> dict:
    """Strictly verify submission file integrity, column order, coordinates, and probabilities."""
    assert os.path.isfile(csv_path), f"Missing output CSV: {csv_path}"
    df_chk = pd.read_csv(csv_path)
    assert list(df_chk.columns) == [
        "slide_id",
        "detections",
    ], f"Invalid columns in {csv_path}: {list(df_chk.columns)}"
    assert (
        list(df_chk["slide_id"]) == expected_slide_ids
    ), f"Slide ID order mismatch in {csv_path}"

    total_dets = 0
    slides_with_dets = 0
    for sid, det_str in zip(df_chk["slide_id"], df_chk["detections"]):
        parsed = json.loads(det_str)
        assert isinstance(parsed, list), f"{sid}: detections must be a list"
        meta = slide_metadata[sid]
        w0, h0 = int(meta["width0"]), int(meta["height0"])
        if len(parsed) > 0:
            slides_with_dets += 1
        for item in parsed:
            assert isinstance(item, list) and len(item) == 3, f"{sid}: bad triple {item}"
            p, x, y = item
            assert isinstance(p, (int, float)) and math.isfinite(p) and 0.0 <= p <= 1.0
            assert isinstance(x, int) and 0 <= x < w0, f"{sid}: x={x} out of [0,{w0})"
            assert isinstance(y, int) and 0 <= y < h0, f"{sid}: y={y} out of [0,{h0})"
            total_dets += 1

    return {
        "n_slides": len(df_chk),
        "slides_with_dets": slides_with_dets,
        "total_dets": total_dets,
    }


ALL_STAGE1_MODELS = []
for f in sorted(STAGE1_FOLD_MODELS.keys()):
    for m_s1 in STAGE1_FOLD_MODELS[f]:
        m_s1.to(DEVICE).eval()
        ALL_STAGE1_MODELS.append(m_s1)
ALL_STAGE2_PAIRS = []
for f in sorted(STAGE2_FOLD_MODELS.keys()):
    for m_s2, temp, arch_tag in STAGE2_FOLD_MODELS[f]:
        m_s2.to(DEVICE).eval()
        ALL_STAGE2_PAIRS.append((m_s2, temp, arch_tag))


# ==============================================================================
# 24. OFFICIAL HOLD-OUT VALIDATION INFERENCE & FROC SCORING (54 SLIDES)
# ==============================================================================
print(
    f"[Validation] Running {len(ALL_STAGE1_MODELS)}-model Stage-1 + "
    f"{len(ALL_STAGE2_PAIRS)}-model Stage-2 + Stage-3 ensemble WSI inference "
    f"on all {len(val_df)} hold-out validation slides..."
)
val_slide_candidates = run_wsi_inference_batch(
    slides_df=val_df,
    stage1_models_fn=lambda _rd: ALL_STAGE1_MODELS,
    stage2_pairs_fn=lambda _rd: ALL_STAGE2_PAIRS,
    tag="Validation",
)

val_slide_ids = list(val_df["slide_id"])
val_dets_by_slide = {
    sid: score_slide_candidates_to_detections(
        slide_id=sid,
        cands=val_slide_candidates.get(sid, []),
        reranker=stage3_reranker,
        blend_weights=best_blend,
        nms_radius_um=best_nms_radius_um,
        blend_mode=best_blend_mode,
        same_comp_nms_radius_um=best_same_comp_nms_radius_um,
        valley_ratio_thr=best_valley_ratio_thr,
    )
    for sid in val_slide_ids
}

write_detections_csv(val_slide_ids, val_dets_by_slide, VAL_PRED_PATH)
val_chk = verify_detections_csv(VAL_PRED_PATH, val_slide_ids)
print(
    f"[Validation] Wrote {VAL_PRED_PATH} | slides={val_chk['n_slides']}, "
    f"slides_with_dets={val_chk['slides_with_dets']}, total_dets={val_chk['total_dets']}"
)

subprocess.run(
    [
        sys.executable,
        SCORER_PATH,
        "--submission",
        VAL_PRED_PATH,
        "--output",
        VAL_SCORE_PATH,
    ],
    check=True,
)
with open(VAL_SCORE_PATH, "r") as f:
    val_score_json = json.load(f)
validation_froc = float(val_score_json["score"])
print(f"[Validation] Official CAMELYON16 FROC payload: {val_score_json}")


# ==============================================================================
# 25. FULL TEST SET INFERENCE & SUBMISSION GENERATION (129 SLIDES)
# ==============================================================================
print(
    f"[Test] Running identical {len(ALL_STAGE1_MODELS)}-model Stage-1 + "
    f"{len(ALL_STAGE2_PAIRS)}-model Stage-2 + Stage-3 ensemble WSI inference "
    f"on all {len(test_df)} test slides..."
)
test_slide_candidates = run_wsi_inference_batch(
    slides_df=test_df,
    stage1_models_fn=lambda _rd: ALL_STAGE1_MODELS,
    stage2_pairs_fn=lambda _rd: ALL_STAGE2_PAIRS,
    tag="Test",
)

test_slide_ids = list(test_df["slide_id"])
test_dets_by_slide = {
    sid: score_slide_candidates_to_detections(
        slide_id=sid,
        cands=test_slide_candidates.get(sid, []),
        reranker=stage3_reranker,
        blend_weights=best_blend,
        nms_radius_um=best_nms_radius_um,
        blend_mode=best_blend_mode,
        same_comp_nms_radius_um=best_same_comp_nms_radius_um,
        valley_ratio_thr=best_valley_ratio_thr,
    )
    for sid in test_slide_ids
}

write_detections_csv(test_slide_ids, test_dets_by_slide, SUBMISSION_PATH)
sub_chk = verify_detections_csv(SUBMISSION_PATH, test_slide_ids)

print(
    f"[Test Complete] Saved verified submission to {SUBMISSION_PATH} | "
    f"slides={sub_chk['n_slides']}, slides_with_dets={sub_chk['slides_with_dets']}, "
    f"total_dets={sub_chk['total_dets']} | Total elapsed={time.time() - t_step1_start:.1f}s"
)
print(f"Final Validation Score: {validation_froc}")