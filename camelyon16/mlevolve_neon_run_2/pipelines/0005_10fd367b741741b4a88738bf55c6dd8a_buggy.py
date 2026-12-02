import os
import io
import gc
import re
import csv
import sys
import copy
import json
import math
import time
import random
import pickle
import threading
import subprocess
import xml.etree.ElementTree as ET
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import quote

import cv2
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from PIL import Image
import tifffile
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import RobustScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import timm
import lightgbm as lgb

# ==============================================================================
# 1. Global Configuration, Determinism, Device & Directory Setup
# ==============================================================================
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


seed_everything(SEED)

DATA_CONFIG = {
    "input_dir": "./input",
    "working_dir": "./working",
    "submission_dir": "./submission",
    "aws_region": "us-west-2",
    "seed": SEED,
    # Physical resolution targets (microns per pixel) for scanner-invariant views
    "coarse_target_mpp": 16.0,  # ~level 6, fast thumbnail tissue masking
    "grid_target_mpp": 2.0,  # ~level 3 (~5x), dense whole-slide context grid
    "fine_target_mpp": 1.0,  # ~level 2 (~10x), high-detail cellular view
    "patch_size": 224,  # px for both grid (448um FoV) and fine (224um FoV)
    "grid_stride_um": 320.0,  # ~28% overlap on 448um grid patches
    "max_grid_patches_per_slide": 2400,
    # Training patch sampling budget (strictly on split == 'train')
    "max_pos_per_slide": 220,
    "pos_per_micro_lesion": 48,
    "pos_per_macro_lesion": 100,
    "pos_per_itc_lesion": 10,
    "neg_per_complete_tumor_slide": 80,
    "neg_per_normal_slide": 96,
    "neg_safety_margin_um": 150.0,
    "min_patch_tissue_frac": 0.12,
    "jpeg_quality": 92,
    # Concurrency & S3 I/O
    "io_workers_meta": 12,
    "io_workers_patches": 8,
    "http_timeout": 30,
    "http_max_retries": 5,
    "range_block_size": 256 * 1024,
    "range_coalesce_gap": 48 * 1024,
    "range_coalesce_max": 4 * 1024 * 1024,
}

os.makedirs(DATA_CONFIG["working_dir"], exist_ok=True)
os.makedirs(DATA_CONFIG["submission_dir"], exist_ok=True)
TISSUE_MASK_DIR = os.path.join(DATA_CONFIG["working_dir"], "tissue_masks")
TRAIN_ANNO_DIR = os.path.join(DATA_CONFIG["working_dir"], "train_annotations")
os.makedirs(TISSUE_MASK_DIR, exist_ok=True)
os.makedirs(TRAIN_ANNO_DIR, exist_ok=True)

ARTIFACT_PATHS = {
    "slide_catalog": os.path.join(DATA_CONFIG["working_dir"], "slide_catalog.parquet"),
    "train_patches_manifest": os.path.join(
        DATA_CONFIG["working_dir"], "train_patches_manifest.parquet"
    ),
    "train_patches_bin": os.path.join(
        DATA_CONFIG["working_dir"], "train_patches_jpeg.bin"
    ),
    "feature_scaler": os.path.join(
        DATA_CONFIG["working_dir"], "patch_feature_scaler.pkl"
    ),
    "data_config": os.path.join(DATA_CONFIG["working_dir"], "data_config.json"),
}

# 28 domain-engineered H&E Optical Density, morphometric, texture & slide-relative features
PATCH_FEATURE_NAMES = [
    "tissue_frac",
    "H_mean",
    "H_std",
    "H_q75",
    "H_q90",
    "H_q95",
    "E_mean",
    "E_std",
    "E_q90",
    "R_mean",
    "HE_ratio_mean",
    "HE_ratio_q90",
    "nuclear_frac",
    "nuclei_high_frac",
    "laplacian_var_log",
    "H_grad_mean",
    "H_grad_q90",
    "sat_mean",
    "sat_std",
    "val_mean",
    "val_std",
    "dist_to_edge_mm",
    "edge_near_flag",
    "H_mean_rel",
    "H_q90_rel",
    "E_mean_rel",
    "HE_ratio_rel",
    "val_mean_rel",
]

# 36 region-level features for Stage-3 LightGBM Lesion-Proposal Scoring
PROPOSAL_FEATURE_NAMES = [
    "ctx_prob_peak",
    "ctx_prob_q90",
    "ctx_prob_mean",
    "ctx_logit_peak",
    "ctx_logit_mean",
    "grid_prob_peak",
    "grid_prob_mean",
    "grid_frac_peak",
    "grid_frac_mean",
    "fine_prob_peak",
    "fine_prob_mean",
    "joint_prob_peak",
    "joint_prob_mean",
    "fine_frac_peak",
    "delta_ctx_minus_grid",
    "delta_fine_minus_grid",
    "delta_joint_minus_ctx",
    "multiscale_geo_mean",
    "slide_mil_prob",
    "slide_ctx_max",
    "slide_ctx_q99",
    "slide_ctx_q95",
    "slide_num_tokens_log",
    "peak_to_slide_max_ratio",
    "peak_minus_slide_q99",
    "proposal_rank_in_slide",
    "num_tokens_in_cc",
    "area_mm2",
    "equiv_diam_um",
    "major_axis_um",
    "minor_axis_um",
    "aspect_ratio",
    "prob_mass_sum",
    "peak_sharpness_ratio",
    "dist_to_edge_mm_min",
    "H_mean_rel_peak",
]

MODEL_CONFIG = {
    "device": str(DEVICE),
    "seed": SEED,
    "pretrained_provenance": {
        "backbone_name": "convnext_tiny.fb_in22k_ft_in1k",
        "fallback_backbones": ["convnext_tiny.in12k_ft_in1k", "convnext_tiny"],
        "source": "timm (Facebook/Meta ImageNet-22k pretrained, ImageNet-1k fine-tuned)",
        "camelyon16_overlap": "None (natural-image ImageNet-22k/1k weights only; no histopathology or CAMELYON16 detector weights)",
    },
    "patch_model": {
        "backbone_name": "convnext_tiny.fb_in22k_ft_in1k",
        "num_tab_features": len(PATCH_FEATURE_NAMES),
        "embed_dim": 256,
        "tab_hidden_dim": 128,
        "drop_rate": 0.25,
        "drop_path_rate": 0.15,
        "ema_decay": 0.996,
        "lr_backbone": 1.5e-4,
        "lr_head": 6.0e-4,
        "weight_decay": 1.5e-2,
        "min_lr_ratio": 0.02,
        "warmup_ratio": 0.10,
        "gamma_pos": 1.0,
        "gamma_neg": 2.5,
        "label_smoothing": 0.02,
        "w_joint_cls": 1.00,
        "w_grid_cls": 0.70,
        "w_fine_cls": 0.65,
        "w_grid_frac": 0.35,
        "w_fine_frac": 0.35,
        "w_scale_consist": 0.10,
    },
    "slide_model": {
        "embed_dim": 256,
        "num_tab_features": len(PATCH_FEATURE_NAMES),
        "d_model": 192,
        "n_heads": 6,
        "n_layers": 3,
        "ffn_mult": 2.5,
        "dropout": 0.25,
        "drop_path_rate": 0.15,
        "fourier_num_bands": 12,
        "lr": 3.0e-4,
        "weight_decay": 2.0e-2,
        "min_lr_ratio": 0.02,
        "warmup_ratio": 0.12,
        "token_gamma_pos": 1.0,
        "token_gamma_neg": 2.5,
        "token_pos_weight": 2.5,
        "w_token_focal": 1.00,
        "w_slide_mil": 0.75,
        "w_neg_topk_fp": 1.25,
        "neg_topk_k": 8,
        "w_spatial_smooth": 0.08,
        "smooth_radius_mm": 0.55,
    },
    "proposal_lgbm": {
        "num_features": len(PROPOSAL_FEATURE_NAMES),
        "params": {
            "objective": "binary",
            "metric": "average_precision",
            "boosting_type": "gbdt",
            "n_estimators": 800,
            "learning_rate": 0.03,
            "num_leaves": 15,
            "max_depth": 4,
            "min_child_samples": 18,
            "subsample": 0.80,
            "subsample_freq": 1,
            "colsample_bytree": 0.75,
            "reg_alpha": 1.5,
            "reg_lambda": 5.0,
            "is_unbalance": False,
            "random_state": SEED,
            "n_jobs": 4,
            "verbose": -1,
        },
        "early_stopping_rounds": 60,
    },
    "checkpoints": {
        "patch_encoder": os.path.join(
            DATA_CONFIG["working_dir"], "stage1_patch_encoder_ema.pt"
        ),
        "slide_transformer": os.path.join(
            DATA_CONFIG["working_dir"], "stage2_slide_transformer.pt"
        ),
        "proposal_lgbm": os.path.join(
            DATA_CONFIG["working_dir"], "stage3_proposal_lgbm.pkl"
        ),
        "calibrator": os.path.join(
            DATA_CONFIG["working_dir"], "stage3_prob_calibrator.pkl"
        ),
        "model_config": os.path.join(DATA_CONFIG["working_dir"], "model_config.json"),
    },
}

TRAIN_CONFIG = {
    "s1_epochs": 8,
    "s1_batch_size": 64,
    "s1_num_workers": 4,
    "s1_val_frac": 0.15,
    "s1_patience": 3,
    "s1_grad_clip": 2.0,
    "token_cache_dir": os.path.join(DATA_CONFIG["working_dir"], "slide_tokens"),
    "token_io_workers": 5,
    "token_max_inflight": 6,
    "token_gpu_batch_size": 128,
    "n_cv_folds": 5,
    "s2_epochs": 28,
    "s2_batch_size": 4,
    "s2_grad_accum": 2,
    "s2_patience": 7,
    "s2_grad_clip": 1.5,
    "s2_token_drop_prob": 0.10,
    "s2_emb_noise_std": 0.03,
    "s2_logit_noise_std": 0.08,
    "prop_cc_thresh": 0.08,
    "prop_peak_min_thresh": 0.015,
    "prop_subpeak_thresh": 0.18,
    "prop_subpeak_sep_um": 850.0,
    "prop_nms_dist_um": 450.0,
    "max_proposals_per_slide": 22,
    "fine_io_workers": 6,
    "fine_tta_views": 4,
    "min_det_confidence": 0.005,
    "official_scorer_path": "/data/estrauss-ldap/camelyon16-v2/scripts/score_validation.py",
    "val_pred_csv": os.path.join(
        DATA_CONFIG["working_dir"], "validation_predictions.csv"
    ),
    "val_ablation_csv": os.path.join(
        DATA_CONFIG["working_dir"], "validation_predictions_stage2_ablation.csv"
    ),
    "val_score_json": os.path.join(DATA_CONFIG["working_dir"], "validation_score.json"),
    "val_ablation_json": os.path.join(
        DATA_CONFIG["working_dir"], "validation_score_stage2_ablation.json"
    ),
    "submission_csv": os.path.join(DATA_CONFIG["submission_dir"], "submission.csv"),
}

os.makedirs(TRAIN_CONFIG["token_cache_dir"], exist_ok=True)

USE_AMP = DEVICE.type == "cuda"
AMP_DTYPE = (
    torch.bfloat16
    if (USE_AMP and torch.cuda.is_bf16_supported())
    else (torch.float16 if USE_AMP else torch.float32)
)
USE_GRAD_SCALER = USE_AMP and (AMP_DTYPE == torch.float16)

H_REL_FEAT_IDX = PATCH_FEATURE_NAMES.index("H_mean_rel")

# Ruifrok-Johnston Optical Density H&E Stain Deconvolution Matrix
_HE_STAIN_MATRIX = np.array(
    [
        [0.650, 0.704, 0.286],
        [0.072, 0.990, 0.105],
        [0.268, 0.570, 0.776],
    ],
    dtype=np.float32,
)
_HE_STAIN_MATRIX /= np.linalg.norm(_HE_STAIN_MATRIX, axis=1, keepdims=True)
_HE_DECONV_MATRIX = np.linalg.inv(_HE_STAIN_MATRIX).astype(np.float32)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# ==============================================================================
# 2. Thread-Safe Anonymous S3 HTTPS Byte-Range Reader & Multi-Codec WSI Engine
# ==============================================================================
_thread_local = threading.local()


def get_http_session() -> requests.Session:
    """Thread-local persistent Keep-Alive HTTP session for anonymous S3 access."""
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _thread_local.session = sess
    return sess


def s3_uri_to_https(s3_uri: str, region: str = DATA_CONFIG["aws_region"]) -> str:
    """Convert s3://bucket/key URI to virtual-hosted anonymous HTTPS S3 URL."""
    if not s3_uri.startswith("s3://"):
        raise ValueError(f"Expected s3:// URI, got: {s3_uri}")
    without_scheme = s3_uri[5:]
    bucket, key = without_scheme.split("/", 1)
    encoded_key = quote(key, safe="/")
    return f"https://{bucket}.s3.{region}.amazonaws.com/{encoded_key}"


def http_get_bytes(url: str, start: int = None, end: int = None) -> bytes:
    """Fetch full object or inclusive byte range [start, end] with retries."""
    headers = {}
    if start is not None and end is not None:
        headers["Range"] = f"bytes={start}-{end}"
    sess = get_http_session()
    max_retries = DATA_CONFIG["http_max_retries"]
    timeout = DATA_CONFIG["http_timeout"]
    last_err = None
    for attempt in range(max_retries):
        try:
            resp = sess.get(url, headers=headers, timeout=timeout)
            if resp.status_code in (200, 206):
                return resp.content
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep((0.4 * (2**attempt)) + random.uniform(0.0, 0.25))
                continue
            resp.raise_for_status()
        except requests.RequestException as exc:
            last_err = exc
            time.sleep((0.4 * (2**attempt)) + random.uniform(0.0, 0.25))
    raise RuntimeError(f"Failed S3 HTTP GET {url} range=({start},{end}): {last_err}")


def http_head_size(url: str) -> int:
    """Retrieve remote object byte length via HEAD request."""
    sess = get_http_session()
    for attempt in range(DATA_CONFIG["http_max_retries"]):
        try:
            resp = sess.head(url, timeout=DATA_CONFIG["http_timeout"])
            if resp.status_code == 200 and "Content-Length" in resp.headers:
                return int(resp.headers["Content-Length"])
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(0.4 * (2**attempt))
                continue
        except requests.RequestException:
            time.sleep(0.4 * (2**attempt))
    raise RuntimeError(f"Failed to determine Content-Length for {url}")


class S3ByteRangeFile(io.RawIOBase):
    """Seekable read-only file-like object backed by anonymous S3 HTTP Range reads."""

    def __init__(
        self,
        s3_uri: str,
        size: int = None,
        block_size: int = DATA_CONFIG["range_block_size"],
        max_blocks: int = 48,
    ):
        self.s3_uri = s3_uri
        self.url = s3_uri_to_https(s3_uri)
        self.size = (
            int(size) if (size is not None and size > 0) else http_head_size(self.url)
        )
        self.block_size = int(block_size)
        self.max_blocks = int(max_blocks)
        self._pos = 0
        self._cache = OrderedDict()
        self._closed = False

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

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
            raise ValueError(f"Unsupported whence: {whence}")
        self._pos = max(0, min(self.size, int(new_pos)))
        return self._pos

    def _get_block(self, block_idx: int) -> bytes:
        if block_idx in self._cache:
            self._cache.move_to_end(block_idx)
            return self._cache[block_idx]
        start = block_idx * self.block_size
        end = min(self.size - 1, start + self.block_size - 1)
        data = http_get_bytes(self.url, start, end)
        self._cache[block_idx] = data
        if len(self._cache) > self.max_blocks:
            self._cache.popitem(last=False)
        return data

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self.size:
            return b""
        if size is None or size < 0:
            size = self.size - self._pos
        size = min(int(size), self.size - self._pos)
        if size <= 0:
            return b""

        if size > self.block_size * 2:
            data = http_get_bytes(self.url, self._pos, self._pos + size - 1)
            self._pos += len(data)
            return data

        out = bytearray()
        remaining = size
        while remaining > 0 and self._pos < self.size:
            b_idx = self._pos // self.block_size
            b_off = self._pos % self.block_size
            block = self._get_block(b_idx)
            take = min(remaining, len(block) - b_off)
            if take <= 0:
                break
            out.extend(block[b_off : b_off + take])
            self._pos += take
            remaining -= take
        return bytes(out)

    def readinto(self, b) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n

    def fetch_coalesced_ranges(
        self,
        ranges: list,
        gap: int = DATA_CONFIG["range_coalesce_gap"],
        max_chunk: int = DATA_CONFIG["range_coalesce_max"],
    ) -> list:
        """Coalesce nearby byte ranges into minimal HTTP Range requests."""
        n = len(ranges)
        results = [b""] * n
        valid = [
            (i, int(off), int(cnt))
            for i, (off, cnt) in enumerate(ranges)
            if off > 0 and cnt > 0
        ]
        if not valid:
            return results

        valid.sort(key=lambda x: x[1])
        groups = []
        g_start = valid[0][1]
        g_end = valid[0][1] + valid[0][2]
        g_items = [valid[0]]

        for item in valid[1:]:
            _, off, cnt = item
            end = off + cnt
            if (off - g_end) <= gap and (max(g_end, end) - g_start) <= max_chunk:
                g_end = max(g_end, end)
                g_items.append(item)
            else:
                groups.append((g_start, g_end, g_items))
                g_start = off
                g_end = end
                g_items = [item]
        groups.append((g_start, g_end, g_items))

        for g_start, g_end, g_items in groups:
            chunk = http_get_bytes(self.url, g_start, g_end - 1)
            for orig_idx, off, cnt in g_items:
                rel = off - g_start
                results[orig_idx] = chunk[rel : rel + cnt]
        return results

    def close(self) -> None:
        self._cache.clear()
        self._closed = True


def _extract_mpp_from_page0(page0) -> tuple:
    """Parse physical pixel spacing (mpp_x, mpp_y) in microns from TIFF page 0."""
    mpp_x, mpp_y = None, None
    tags = page0.tags

    try:
        res_unit = tags["ResolutionUnit"].value if "ResolutionUnit" in tags else None
        x_res = tags["XResolution"].value if "XResolution" in tags else None
        y_res = tags["YResolution"].value if "YResolution" in tags else None

        def _rat_to_float(v):
            if isinstance(v, (tuple, list)) and len(v) == 2 and v[1] != 0:
                return float(v[0]) / float(v[1])
            return float(v) if v is not None else 0.0

        if res_unit is not None and x_res is not None and y_res is not None:
            unit_int = int(res_unit)
            unit_um = 10000.0 if unit_int == 3 else (25400.0 if unit_int == 2 else None)
            if unit_um is not None:
                rx = _rat_to_float(x_res)
                ry = _rat_to_float(y_res)
                if rx > 0 and ry > 0:
                    cx = unit_um / rx
                    cy = unit_um / ry
                    if 0.05 <= cx <= 2.5 and 0.05 <= cy <= 2.5:
                        mpp_x, mpp_y = cx, cy
    except Exception:
        pass

    if mpp_x is None or mpp_y is None:
        desc = getattr(page0, "description", "") or ""
        m = re.search(r"MPP\s*=\s*([0-9.eE+-]+)", desc)
        if m:
            val = float(m.group(1))
            if 0.05 <= val <= 2.5:
                mpp_x, mpp_y = val, val
        if mpp_x is None:
            mx = re.search(r'PhysicalSizeX="([0-9.eE+-]+)"', desc)
            my = re.search(r'PhysicalSizeY="([0-9.eE+-]+)"', desc)
            if mx and my:
                vx, vy = float(mx.group(1)), float(my.group(1))
                if 0.05 <= vx <= 2.5 and 0.05 <= vy <= 2.5:
                    mpp_x, mpp_y = vx, vy
        if mpp_x is None:
            m_ps = re.search(
                r"DICOM_PIXEL_SPACING[^0-9]*([0-9.eE+-]+)[^0-9]+([0-9.eE+-]+)", desc
            )
            if m_ps:
                vx, vy = float(m_ps.group(1)) * 1000.0, float(m_ps.group(2)) * 1000.0
                if 0.05 <= vx <= 2.5 and 0.05 <= vy <= 2.5:
                    mpp_x, mpp_y = vx, vy

    if mpp_x is None or mpp_y is None:
        return 0.243, 0.243, True
    return float(mpp_x), float(mpp_y), False


def _decode_single_tiff_tile(
    page, raw_bytes: bytes, tile_idx: int, tile_h: int, tile_w: int
) -> np.ndarray:
    """Decode one TIFF tile to RGB uint8 via tifffile.decode with JPEG-tables Pillow fallback."""
    if not raw_bytes:
        return np.full((tile_h, tile_w, 3), 255, dtype=np.uint8)

    jpegtables = getattr(page, "jpegtables", None)
    if jpegtables is None and "JPEGTables" in page.tags:
        jpegtables = page.tags["JPEGTables"].value

    try:
        decoded, _, _ = page.decode(raw_bytes, tile_idx, jpegtables=jpegtables)
        arr = np.asarray(decoded)
        while arr.ndim > 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] > 3:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr
    except Exception:
        pass

    comp = int(page.compression)
    if comp in (6, 7):
        buf = raw_bytes
        if jpegtables is not None and len(jpegtables) >= 4:
            jt = bytes(jpegtables)
            if jt.endswith(b"\xff\xd9"):
                jt = jt[:-2]
            if buf.startswith(b"\xff\xd8"):
                buf = buf[2:]
            buf = jt + buf
        img = Image.open(io.BytesIO(buf)).convert("RGB")
        return np.asarray(img, dtype=np.uint8)

    if comp == 1:
        spp = int(page.samplesperpixel)
        arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(tile_h, tile_w, spp)
        return arr[:, :, :3] if spp >= 3 else np.repeat(arr, 3, axis=-1)

    raise RuntimeError(f"Unable to decode TIFF tile idx={tile_idx}, compression={comp}")


class S3WSIReader:
    """On-demand S3 Whole-Slide Image reader with coalesced tile fetching and LRU caching."""

    def __init__(self, s3_uri: str, file_size: int = None, tile_cache_max: int = 256):
        self.s3_uri = s3_uri
        self.file_size = file_size
        self.tile_cache_max = int(tile_cache_max)
        self._fp = S3ByteRangeFile(s3_uri, size=file_size)
        self._tif = tifffile.TiffFile(self._fp)
        self._tile_cache = OrderedDict()
        self.meta = self._parse_pyramid_metadata()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self):
        self._tile_cache.clear()
        try:
            self._tif.close()
        except Exception:
            pass
        try:
            self._fp.close()
        except Exception:
            pass

    def _parse_pyramid_metadata(self) -> dict:
        pages = self._tif.pages
        p0 = pages[0]
        w0, h0 = int(p0.imagewidth), int(p0.imagelength)
        mpp_x, mpp_y, mpp_est = _extract_mpp_from_page0(p0)

        levels = [
            {
                "level": 0,
                "page_idx": 0,
                "width": w0,
                "height": h0,
                "ds_x": 1.0,
                "ds_y": 1.0,
                "ds": 1.0,
                "mpp_x": mpp_x,
                "mpp_y": mpp_y,
                "is_tiled": bool(p0.is_tiled),
                "tile_w": int(p0.tilewidth) if p0.is_tiled else w0,
                "tile_h": int(p0.tilelength) if p0.is_tiled else h0,
            }
        ]
        prev_w, prev_h = w0, h0
        for idx in range(1, len(pages)):
            p = pages[idx]
            try:
                pw, ph = int(p.imagewidth), int(p.imagelength)
                spp = int(p.samplesperpixel)
            except Exception:
                continue
            if spp < 3 or pw < 64 or ph < 64:
                continue
            if pw >= prev_w or ph >= prev_h:
                continue
            ds_x = float(w0) / float(pw)
            ds_y = float(h0) / float(ph)
            if ds_x <= 1.2 or ds_y <= 1.2:
                continue
            if abs(ds_x - ds_y) / max(ds_x, ds_y) > 0.08:
                continue
            levels.append(
                {
                    "level": len(levels),
                    "page_idx": idx,
                    "width": pw,
                    "height": ph,
                    "ds_x": ds_x,
                    "ds_y": ds_y,
                    "ds": 0.5 * (ds_x + ds_y),
                    "mpp_x": mpp_x * ds_x,
                    "mpp_y": mpp_y * ds_y,
                    "is_tiled": bool(p.is_tiled),
                    "tile_w": int(p.tilewidth) if p.is_tiled else pw,
                    "tile_h": int(p.tilelength) if p.is_tiled else ph,
                }
            )
            prev_w, prev_h = pw, ph

        return {
            "width_l0": w0,
            "height_l0": h0,
            "mpp_x": mpp_x,
            "mpp_y": mpp_y,
            "mpp_estimated": mpp_est,
            "num_levels": len(levels),
            "levels": levels,
        }

    def select_level_for_mpp(self, target_mpp: float) -> dict:
        """Select pyramid level closest to target_mpp, preferring slight downsampling over upsampling."""
        levels = self.meta["levels"]
        finer = [
            lv
            for lv in levels
            if 0.5 * (lv["mpp_x"] + lv["mpp_y"]) <= target_mpp * 1.35
        ]
        if finer:
            return min(
                finer,
                key=lambda lv: abs(0.5 * (lv["mpp_x"] + lv["mpp_y"]) - target_mpp),
            )
        return min(
            levels, key=lambda lv: abs(0.5 * (lv["mpp_x"] + lv["mpp_y"]) - target_mpp)
        )

    def _fetch_and_cache_tiles(self, page_idx: int, tile_coords: list) -> dict:
        """Batch-fetch missing tiles for a tiled TIFF page using coalesced S3 range reads."""
        page = self._tif.pages[page_idx]
        tw, th = int(page.tilewidth), int(page.tilelength)
        nx = math.ceil(int(page.imagewidth) / tw)
        ny = math.ceil(int(page.imagelength) / th)
        planar = int(getattr(page, "planarconfig", 1))

        tiles = {}
        missing = []
        missing_seen = set()
        for ty, tx in tile_coords:
            if ty < 0 or tx < 0 or ty >= ny or tx >= nx:
                continue
            key = (page_idx, ty, tx)
            if key in self._tile_cache:
                self._tile_cache.move_to_end(key)
                tiles[(ty, tx)] = self._tile_cache[key]
            elif (ty, tx) not in missing_seen:
                missing_seen.add((ty, tx))
                missing.append((ty, tx))
        if not missing:
            return tiles

        if planar != 1:
            full = page.asarray()
            if full.ndim == 3 and full.shape[0] == 3 and full.shape[2] != 3:
                full = np.transpose(full, (1, 2, 0))
            for ty, tx in missing:
                y0, x0 = ty * th, tx * tw
                crop = full[
                    y0 : min(y0 + th, full.shape[0]),
                    x0 : min(x0 + tw, full.shape[1]),
                    :3,
                ]
                tile = np.full((th, tw, 3), 255, dtype=np.uint8)
                tile[: crop.shape[0], : crop.shape[1]] = crop
                self._put_tile((page_idx, ty, tx), tile)
                tiles[(ty, tx)] = tile
            return tiles

        offsets = page.dataoffsets
        counts = page.databytecounts
        req_ranges = []
        req_meta = []
        for ty, tx in missing:
            t_idx = ty * nx + tx
            if t_idx < len(offsets):
                req_ranges.append((int(offsets[t_idx]), int(counts[t_idx])))
            else:
                req_ranges.append((0, 0))
            req_meta.append((ty, tx, t_idx))

        raw_list = self._fp.fetch_coalesced_ranges(req_ranges)
        for (ty, tx, t_idx), raw in zip(req_meta, raw_list):
            tile = _decode_single_tiff_tile(page, raw, t_idx, th, tw)
            self._put_tile((page_idx, ty, tx), tile)
            tiles[(ty, tx)] = tile
        return tiles

    def _put_tile(self, key: tuple, tile: np.ndarray) -> None:
        self._tile_cache[key] = tile
        self._tile_cache.move_to_end(key)
        if len(self._tile_cache) > self.tile_cache_max:
            self._tile_cache.popitem(last=False)

    def read_level_image(self, level_info: dict) -> np.ndarray:
        """Read an entire coarse pyramid level efficiently via coalesced byte-range tile reads."""
        page_idx = level_info["page_idx"]
        page = self._tif.pages[page_idx]
        w, h = level_info["width"], level_info["height"]

        if not level_info["is_tiled"]:
            arr = page.asarray()
            if arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1)
            elif arr.ndim == 3 and arr.shape[2] > 3:
                arr = arr[:, :, :3]
            return arr.astype(np.uint8)

        tw, th = level_info["tile_w"], level_info["tile_h"]
        nx = math.ceil(w / tw)
        ny = math.ceil(h / th)
        coords = [(ty, tx) for ty in range(ny) for tx in range(nx)]
        tiles = self._fetch_and_cache_tiles(page_idx, coords)

        canvas = np.full((h, w, 3), 255, dtype=np.uint8)
        for ty, tx in coords:
            tile = tiles[(ty, tx)]
            y0, x0 = ty * th, tx * tw
            vh = min(th, h - y0, tile.shape[0])
            vw = min(tw, w - x0, tile.shape[1])
            canvas[y0 : y0 + vh, x0 : x0 + vw] = tile[:vh, :vw]
        return canvas

    def read_region_level(
        self, level_info: dict, x_start: int, y_start: int, width: int, height: int
    ) -> np.ndarray:
        """Read an RGB crop [x_start:x_start+width, y_start:y_start+height] at a given pyramid level."""
        page_idx = level_info["page_idx"]
        img_w, img_h = level_info["width"], level_info["height"]
        out = np.full((height, width, 3), 255, dtype=np.uint8)

        ix0 = max(0, x_start)
        iy0 = max(0, y_start)
        ix1 = min(img_w, x_start + width)
        iy1 = min(img_h, y_start + height)
        if ix1 <= ix0 or iy1 <= iy0:
            return out

        if not level_info["is_tiled"]:
            full = self.read_level_image(level_info)
            out[iy0 - y_start : iy1 - y_start, ix0 - x_start : ix1 - x_start] = full[
                iy0:iy1, ix0:ix1
            ]
            return out

        tw, th = level_info["tile_w"], level_info["tile_h"]
        tx0, tx1 = ix0 // tw, (ix1 - 1) // tw
        ty0, ty1 = iy0 // th, (iy1 - 1) // th
        coords = [(ty, tx) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]
        tiles = self._fetch_and_cache_tiles(page_idx, coords)

        for ty, tx in coords:
            tile = tiles[(ty, tx)]
            tile_x0, tile_y0 = tx * tw, ty * th
            ov_x0 = max(ix0, tile_x0)
            ov_y0 = max(iy0, tile_y0)
            ov_x1 = min(ix1, tile_x0 + tw, tile_x0 + tile.shape[1])
            ov_y1 = min(iy1, tile_y0 + th, tile_y0 + tile.shape[0])
            if ov_x1 > ov_x0 and ov_y1 > ov_y0:
                out[
                    ov_y0 - y_start : ov_y1 - y_start, ov_x0 - x_start : ov_x1 - x_start
                ] = tile[
                    ov_y0 - tile_y0 : ov_y1 - tile_y0, ov_x0 - tile_x0 : ov_x1 - tile_x0
                ]
        return out

    def read_physical_patches_batch(
        self,
        centers_l0: list,
        target_mpp: float,
        patch_size: int = DATA_CONFIG["patch_size"],
    ) -> list:
        """Batch-extract physical-resolution-aligned RGB patches centered at level-0 coords."""
        if not centers_l0:
            return []
        lv = self.select_level_for_mpp(target_mpp)
        page_idx = lv["page_idx"]
        fov_um = float(patch_size) * float(target_mpp)
        crop_w = max(16, int(round(fov_um / lv["mpp_x"])))
        crop_h = max(16, int(round(fov_um / lv["mpp_y"])))

        boxes = []
        needed_tiles = set()
        tw, th = lv["tile_w"], lv["tile_h"]
        img_w, img_h = lv["width"], lv["height"]
        for cx0, cy0 in centers_l0:
            cx_l = float(cx0) / lv["ds_x"]
            cy_l = float(cy0) / lv["ds_y"]
            xs = int(round(cx_l - crop_w / 2.0))
            ys = int(round(cy_l - crop_h / 2.0))
            boxes.append((xs, ys))
            if lv["is_tiled"]:
                ix0, iy0 = max(0, xs), max(0, ys)
                ix1, iy1 = min(img_w, xs + crop_w), min(img_h, ys + crop_h)
                if ix1 > ix0 and iy1 > iy0:
                    for ty in range(iy0 // th, (iy1 - 1) // th + 1):
                        for tx in range(ix0 // tw, (ix1 - 1) // tw + 1):
                            needed_tiles.add((ty, tx))

        if lv["is_tiled"] and needed_tiles:
            sorted_tiles = sorted(needed_tiles)
            chunk_cap = max(32, self.tile_cache_max // 2)
            if len(sorted_tiles) <= chunk_cap:
                self._fetch_and_cache_tiles(page_idx, sorted_tiles)

        patches = []
        interp = (
            cv2.INTER_AREA
            if (crop_w > patch_size or crop_h > patch_size)
            else cv2.INTER_LINEAR
        )
        for xs, ys in boxes:
            crop = self.read_region_level(lv, xs, ys, crop_w, crop_h)
            if crop.shape[0] != patch_size or crop.shape[1] != patch_size:
                crop = cv2.resize(crop, (patch_size, patch_size), interpolation=interp)
            patches.append(crop)
        return patches


# ==============================================================================
# 3. Optical-Density + HSV Tissue Masking & H&E Stain Feature Engineering
# ==============================================================================
def rgb_to_od_and_he(rgb: np.ndarray) -> tuple:
    """Convert RGB uint8 image to Optical Density norm and Ruifrok-Johnston (H, E, R) channels."""
    od = -np.log10((rgb.astype(np.float32) + 1.0) / 256.0)
    od_norm = np.linalg.norm(od, axis=-1)
    stains = np.tensordot(od, _HE_DECONV_MATRIX.T, axes=([-1], [0]))
    H = np.clip(stains[..., 0], 0.0, 2.5)
    E = np.clip(stains[..., 1], 0.0, 2.5)
    R = np.clip(stains[..., 2], -1.0, 2.5)
    return od_norm, H, E, R


def build_tissue_mask_and_slide_baseline(
    coarse_rgb: np.ndarray, mpp_x: float, mpp_y: float
) -> tuple:
    """Build clean binary tissue mask + slide-level robust H&E stain baseline purely from RGB pixels."""
    od_norm, H, E, _ = rgb_to_od_and_he(coarse_rgb)
    hsv = cv2.cvtColor(coarse_rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[..., 1].astype(np.float32)
    val = hsv[..., 2].astype(np.float32)

    r_ch = coarse_rgb[..., 0].astype(np.int16)
    g_ch = coarse_rgb[..., 1].astype(np.int16)
    b_ch = coarse_rgb[..., 2].astype(np.int16)

    not_black = ~((r_ch < 12) & (g_ch < 12) & (b_ch < 12))
    not_ink = ~((g_ch > r_ch + 22) | ((b_ch > r_ch + 38) & (val < 150)))

    sat_u8 = hsv[..., 1]
    od_u8 = np.clip(od_norm * 180.0, 0, 255).astype(np.uint8)
    otsu_s, _ = (
        cv2.threshold(sat_u8[not_black], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.any(not_black)
        else (20, None)
    )
    otsu_od, _ = (
        cv2.threshold(od_u8[not_black], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.any(not_black)
        else (25, None)
    )
    thr_s = float(np.clip(otsu_s * 0.65, 14.0, 42.0))
    thr_od = float(np.clip((otsu_od / 180.0) * 0.65, 0.08, 0.22))

    raw_tissue = (
        ((sat > thr_s) | (od_norm > thr_od)) & (val < 238.0) & not_black & not_ink
    ).astype(np.uint8)

    px_mpp = 0.5 * (mpp_x + mpp_y)
    close_r = max(2, int(round(80.0 / max(px_mpp, 1.0))))
    open_r = max(1, int(round(30.0 / max(px_mpp, 1.0))))
    dilate_r = max(2, int(round(100.0 / max(px_mpp, 1.0))))

    k_close = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * close_r + 1, 2 * close_r + 1)
    )
    k_open = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * open_r + 1, 2 * open_r + 1)
    )
    k_dil = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * dilate_r + 1, 2 * dilate_r + 1)
    )

    mask = cv2.morphologyEx(raw_tissue, cv2.MORPH_CLOSE, k_close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)

    min_px = max(8, int(round(15000.0 / (mpp_x * mpp_y))))
    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    clean_mask = np.zeros_like(mask)
    for cc in range(1, num_cc):
        if stats[cc, cv2.CC_STAT_AREA] >= min_px:
            clean_mask[labels == cc] = 1

    if clean_mask.sum() < max(16, min_px):
        clean_mask = ((od_norm > 0.07) & not_black & not_ink).astype(np.uint8)

    core_tissue = clean_mask > 0
    dilated_mask = cv2.dilate(clean_mask, k_dil, iterations=1)

    if np.any(core_tissue):
        h_vals = H[core_tissue]
        e_vals = E[core_tissue]
        he_vals = h_vals / (e_vals + 0.05)
        v_vals = val[core_tissue] / 255.0

        def _med_iqr(arr):
            q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
            return float(q50), float(max(q75 - q25, 0.05))

        h_med, h_iqr = _med_iqr(h_vals)
        e_med, e_iqr = _med_iqr(e_vals)
        he_med, he_iqr = _med_iqr(he_vals)
        v_med, v_iqr = _med_iqr(v_vals)
        h_q90_base = float(np.percentile(h_vals, 90.0))
    else:
        h_med, h_iqr = 0.25, 0.15
        e_med, e_iqr = 0.25, 0.15
        he_med, he_iqr = 0.85, 0.35
        v_med, v_iqr = 0.72, 0.15
        h_q90_base = 0.45

    baseline = {
        "slide_H_med": h_med,
        "slide_H_iqr": h_iqr,
        "slide_H_q90": h_q90_base,
        "slide_E_med": e_med,
        "slide_E_iqr": e_iqr,
        "slide_HE_med": he_med,
        "slide_HE_iqr": he_iqr,
        "slide_val_med": v_med,
        "slide_val_iqr": v_iqr,
        "tissue_area_mm2": float(core_tissue.sum() * mpp_x * mpp_y / 1e6),
        "tissue_fraction": float(core_tissue.mean()),
    }
    return (
        dilated_mask.astype(np.uint8),
        core_tissue.astype(np.uint8),
        H.astype(np.float32),
        baseline,
    )


def extract_patch_he_features(
    patch_rgb: np.ndarray,
    slide_baseline: dict,
    dist_to_edge_mm: float = 1.0,
) -> np.ndarray:
    """Compute 28 H&E Optical-Density, chromatin texture, edge, and slide-relative features."""
    od_norm, H, E, R = rgb_to_od_and_he(patch_rgb)
    hsv = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[..., 1].astype(np.float32) / 255.0
    val = hsv[..., 2].astype(np.float32) / 255.0

    t_mask = (od_norm > 0.10) & (val < 0.94)
    tissue_frac = float(t_mask.mean())

    if tissue_frac < 0.01:
        h_arr, e_arr, r_arr = H.ravel(), E.ravel(), R.ravel()
        s_arr, v_arr = sat.ravel(), val.ravel()
    else:
        h_arr, e_arr, r_arr = H[t_mask], E[t_mask], R[t_mask]
        s_arr, v_arr = sat[t_mask], val[t_mask]

    he_ratio = h_arr / (e_arr + 0.05)

    h_mean = float(h_arr.mean())
    h_std = float(h_arr.std())
    h_q75, h_q90, h_q95 = [float(x) for x in np.percentile(h_arr, [75.0, 90.0, 95.0])]
    e_mean = float(e_arr.mean())
    e_std = float(e_arr.std())
    e_q90 = float(np.percentile(e_arr, 90.0))
    r_mean = float(r_arr.mean())
    he_mean = float(he_ratio.mean())
    he_q90 = float(np.percentile(he_ratio, 90.0))
    nuc_frac = float((h_arr > 0.35).mean())
    nuc_high_frac = float((h_arr > 0.55).mean())

    gray = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    lap_var_log = float(np.log1p(max(lap_var, 0.0)))

    gx = cv2.Sobel(H, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(H, cv2.CV_32F, 0, 1, ksize=3)
    h_grad = np.hypot(gx, gy)
    hg_arr = h_grad[t_mask] if tissue_frac >= 0.01 else h_grad.ravel()
    h_grad_mean = float(hg_arr.mean())
    h_grad_q90 = float(np.percentile(hg_arr, 90.0))

    sat_mean = float(s_arr.mean())
    sat_std = float(s_arr.std())
    val_mean = float(v_arr.mean())
    val_std = float(v_arr.std())

    d_edge = float(np.clip(dist_to_edge_mm, 0.0, 5.0))
    edge_near = float(math.exp(-d_edge / 0.30))

    h_mean_rel = float(
        np.clip(
            (h_mean - slide_baseline["slide_H_med"]) / slide_baseline["slide_H_iqr"],
            -6.0,
            6.0,
        )
    )
    h_q90_rel = float(
        np.clip(
            (h_q90 - slide_baseline["slide_H_q90"]) / slide_baseline["slide_H_iqr"],
            -6.0,
            6.0,
        )
    )
    e_mean_rel = float(
        np.clip(
            (e_mean - slide_baseline["slide_E_med"]) / slide_baseline["slide_E_iqr"],
            -6.0,
            6.0,
        )
    )
    he_rel = float(
        np.clip(
            (he_mean - slide_baseline["slide_HE_med"]) / slide_baseline["slide_HE_iqr"],
            -6.0,
            6.0,
        )
    )
    val_rel = float(
        np.clip(
            (val_mean - slide_baseline["slide_val_med"])
            / slide_baseline["slide_val_iqr"],
            -6.0,
            6.0,
        )
    )

    feats = np.array(
        [
            tissue_frac,
            h_mean,
            h_std,
            h_q75,
            h_q90,
            h_q95,
            e_mean,
            e_std,
            e_q90,
            r_mean,
            he_mean,
            he_q90,
            nuc_frac,
            nuc_high_frac,
            lap_var_log,
            h_grad_mean,
            h_grad_q90,
            sat_mean,
            sat_std,
            val_mean,
            val_std,
            d_edge,
            edge_near,
            h_mean_rel,
            h_q90_rel,
            e_mean_rel,
            he_rel,
            val_rel,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(feats, nan=0.0, posinf=6.0, neginf=-6.0)


# ==============================================================================
# 4. ASAP XML Parsing & Exact Local Patch Labeling (STRICTLY split == 'train')
# ==============================================================================
def fetch_and_parse_train_xml(annotation_uri: str, split_name: str) -> dict:
    """Download and parse ASAP XML Tumor/Exclusion polygons strictly for split == 'train'."""
    assert (
        split_name == "train"
    ), f"DATA LEAKAGE GUARD: XML parsing forbidden for split={split_name}"
    url = s3_uri_to_https(annotation_uri)
    raw_xml = http_get_bytes(url)
    root = ET.fromstring(raw_xml)

    tumor_polys = []
    excl_polys = []
    seen_groups = set()

    for anno in root.findall(".//Annotations/Annotation"):
        group = (anno.attrib.get("PartOfGroup") or "").strip()
        g_low = group.lower()
        seen_groups.add(group)

        coords = []
        for c in anno.findall(".//Coordinates/Coordinate"):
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
        pts = np.array([[x, y] for _, x, y in coords], dtype=np.float32)
        bbox = (
            float(pts[:, 0].min()),
            float(pts[:, 1].min()),
            float(pts[:, 0].max()),
            float(pts[:, 1].max()),
        )
        entry = {"pts": pts, "bbox": bbox, "group": group}

        if g_low in ("exclusion", "_2", "normal"):
            excl_polys.append(entry)
        else:
            tumor_polys.append(entry)

    return {
        "tumor_polys": tumor_polys,
        "excl_polys": excl_polys,
        "seen_groups": sorted(seen_groups),
    }


def analyze_train_lesions(
    xml_data: dict,
    width_l0: int,
    height_l0: int,
    mpp_x: float,
    mpp_y: float,
    eval_mpp: float = 8.0,
) -> tuple:
    """Rasterize train Tumor-minus-Exclusion mask at ~8um/px and classify lesions (itc/micro/macro)."""
    ds_x = max(1.0, eval_mpp / mpp_x)
    ds_y = max(1.0, eval_mpp / mpp_y)
    mw = max(64, int(round(width_l0 / ds_x)))
    mh = max(64, int(round(height_l0 / ds_y)))
    if max(mw, mh) > 4096:
        scale_cap = 4096.0 / float(max(mw, mh))
        mw = max(64, int(round(mw * scale_cap)))
        mh = max(64, int(round(mh * scale_cap)))
    eff_ds_x = float(width_l0) / float(mw)
    eff_ds_y = float(height_l0) / float(mh)
    eff_mpp_x = mpp_x * eff_ds_x
    eff_mpp_y = mpp_y * eff_ds_y

    mask = np.zeros((mh, mw), dtype=np.uint8)
    for poly in xml_data["tumor_polys"]:
        pts = poly["pts"].copy()
        pts[:, 0] = np.clip(pts[:, 0] / eff_ds_x, 0, mw - 1)
        pts[:, 1] = np.clip(pts[:, 1] / eff_ds_y, 0, mh - 1)
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    for poly in xml_data["excl_polys"]:
        pts = poly["pts"].copy()
        pts[:, 0] = np.clip(pts[:, 0] / eff_ds_x, 0, mw - 1)
        pts[:, 1] = np.clip(pts[:, 1] / eff_ds_y, 0, mh - 1)
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 0)

    num_cc, cc_map, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    lesions = []
    for cc in range(1, num_cc):
        area_px = int(stats[cc, cv2.CC_STAT_AREA])
        if area_px <= 0:
            continue
        x0_m = int(stats[cc, cv2.CC_STAT_LEFT])
        y0_m = int(stats[cc, cv2.CC_STAT_TOP])
        w_m = int(stats[cc, cv2.CC_STAT_WIDTH])
        h_m = int(stats[cc, cv2.CC_STAT_HEIGHT])

        ys, xs = np.where(cc_map[y0_m : y0_m + h_m, x0_m : x0_m + w_m] == cc)
        pts_um = np.stack(
            [(xs + x0_m) * eff_mpp_x, (ys + y0_m) * eff_mpp_y], axis=1
        ).astype(np.float32)
        if len(pts_um) >= 5:
            rect = cv2.minAreaRect(pts_um)
            major_um = float(max(rect[1][0], rect[1][1]))
        else:
            major_um = float(math.hypot(w_m * eff_mpp_x, h_m * eff_mpp_y))

        area_mm2 = float(area_px * eff_mpp_x * eff_mpp_y / 1e6)
        if major_um <= 200.0:
            l_class = "itc"
        elif major_um <= 2000.0:
            l_class = "micro"
        else:
            l_class = "macro"

        lesions.append(
            {
                "lesion_id": int(cc),
                "lesion_class": l_class,
                "major_axis_um": major_um,
                "area_mm2": area_mm2,
                "centroid_x0": float(centroids[cc][0] * eff_ds_x),
                "centroid_y0": float(centroids[cc][1] * eff_ds_y),
                "bbox_l0": [
                    float(x0_m * eff_ds_x),
                    float(y0_m * eff_ds_y),
                    float((x0_m + w_m) * eff_ds_x),
                    float((y0_m + h_m) * eff_ds_y),
                ],
                "mask_cc_id": int(cc),
            }
        )

    return lesions, cc_map, eff_ds_x, eff_ds_y


def evaluate_patch_tumor_label(
    cx0: float,
    cy0: float,
    fov_um: float,
    mpp_x: float,
    mpp_y: float,
    xml_data: dict,
    raster_res: int = 64,
) -> tuple:
    """Exact local rasterization of Tumor-minus-Exclusion polygons inside a patch window."""
    if not xml_data or not xml_data["tumor_polys"]:
        return 0.0, 0

    half_w = 0.5 * fov_um / mpp_x
    half_h = 0.5 * fov_um / mpp_y
    x_min, x_max = cx0 - half_w, cx0 + half_w
    y_min, y_max = cy0 - half_h, cy0 + half_h

    ov_tumor = [
        p
        for p in xml_data["tumor_polys"]
        if not (
            p["bbox"][2] < x_min
            or p["bbox"][0] > x_max
            or p["bbox"][3] < y_min
            or p["bbox"][1] > y_max
        )
    ]
    if not ov_tumor:
        return 0.0, 0

    sx = float(raster_res) / (2.0 * half_w)
    sy = float(raster_res) / (2.0 * half_h)
    local_mask = np.zeros((raster_res, raster_res), dtype=np.uint8)

    for p in ov_tumor:
        pts = np.empty_like(p["pts"], dtype=np.int32)
        pts[:, 0] = np.round((p["pts"][:, 0] - x_min) * sx).astype(np.int32)
        pts[:, 1] = np.round((p["pts"][:, 1] - y_min) * sy).astype(np.int32)
        cv2.fillPoly(local_mask, [pts], 1)

    for p in xml_data["excl_polys"]:
        if not (
            p["bbox"][2] < x_min
            or p["bbox"][0] > x_max
            or p["bbox"][3] < y_min
            or p["bbox"][1] > y_max
        ):
            pts = np.empty_like(p["pts"], dtype=np.int32)
            pts[:, 0] = np.round((p["pts"][:, 0] - x_min) * sx).astype(np.int32)
            pts[:, 1] = np.round((p["pts"][:, 1] - y_min) * sy).astype(np.int32)
            cv2.fillPoly(local_mask, [pts], 0)

    frac = float(local_mask.mean())
    mid = raster_res // 2
    center_tumor = int(local_mask[mid - 2 : mid + 2, mid - 2 : mid + 2].mean() >= 0.5)
    return frac, center_tumor


# ==============================================================================
# 5. Reusable Whole-Slide Physical-Resolution Grid & Crop Inference Utilities
# ==============================================================================
def compute_distance_to_edge_mm(
    core_mask: np.ndarray, mpp_x: float, mpp_y: float
) -> np.ndarray:
    """Compute physical distance (mm) from each coarse pixel to the nearest tissue boundary."""
    dist_px = cv2.distanceTransform(core_mask.astype(np.uint8), cv2.DIST_L2, 5)
    return (dist_px * (0.5 * (mpp_x + mpp_y)) / 1000.0).astype(np.float32)


def generate_slide_grid_coords(
    slide_row: dict,
    dilated_mask: np.ndarray,
    core_mask: np.ndarray,
    coarse_ds_x: float,
    coarse_ds_y: float,
    stride_um: float = DATA_CONFIG["grid_stride_um"],
    max_patches: int = DATA_CONFIG["max_grid_patches_per_slide"],
) -> list:
    """Generate deterministic physical-resolution grid centers covering tissue identically across splits."""
    w0, h0 = int(slide_row["width_l0"]), int(slide_row["height_l0"])
    mpp_x, mpp_y = float(slide_row["mpp_x"]), float(slide_row["mpp_y"])
    mh, mw = dilated_mask.shape[:2]
    dist_map_mm = compute_distance_to_edge_mm(
        core_mask, mpp_x * coarse_ds_x, mpp_y * coarse_ds_y
    )

    eff_stride_um = float(stride_um)
    for _ in range(5):
        step_x0 = eff_stride_um / mpp_x
        step_y0 = eff_stride_um / mpp_y
        xs0 = np.arange(0.5 * step_x0, w0, step_x0)
        ys0 = np.arange(0.5 * step_y0, h0, step_y0)

        gx_idx = np.clip((xs0 / coarse_ds_x).astype(np.int32), 0, mw - 1)
        gy_idx = np.clip((ys0 / coarse_ds_y).astype(np.int32), 0, mh - 1)
        grid_mask = dilated_mask[np.ix_(gy_idx, gx_idx)] > 0
        iy_list, ix_list = np.where(grid_mask)
        if len(iy_list) <= max_patches:
            break
        scale_up = math.sqrt(float(len(iy_list)) / float(max_patches)) * 1.04
        eff_stride_um *= scale_up

    coords = []
    for iy, ix in zip(iy_list, ix_list):
        cx0 = float(xs0[ix])
        cy0 = float(ys0[iy])
        mx = int(gx_idx[ix])
        my = int(gy_idx[iy])
        coords.append(
            {
                "cx0": cx0,
                "cy0": cy0,
                "grid_ix": int(ix),
                "grid_iy": int(iy),
                "stride_um": eff_stride_um,
                "dist_to_edge_mm": float(dist_map_mm[my, mx]),
            }
        )
    return coords


def load_slide_tissue_artifacts(slide_id: str) -> dict:
    """Load precomputed coarse tissue mask & geometry for a slide."""
    path = os.path.join(TISSUE_MASK_DIR, f"{slide_id}.npz")
    data = np.load(path)
    return {
        "dilated_mask": data["dilated_mask"],
        "core_mask": data["core_mask"],
        "coarse_H": data["coarse_H"],
        "coarse_ds_x": float(data["coarse_ds_x"]),
        "coarse_ds_y": float(data["coarse_ds_y"]),
    }


def extract_slide_grid_patches_and_features(
    slide_row: dict,
    feature_scaler: RobustScaler = None,
    batch_size: int = 128,
) -> tuple:
    """Stream a slide's dense 2.0 um/px tissue grid directly from S3 (identical across splits)."""
    t_art = load_slide_tissue_artifacts(slide_row["slide_id"])
    grid_coords = generate_slide_grid_coords(
        slide_row,
        t_art["dilated_mask"],
        t_art["core_mask"],
        t_art["coarse_ds_x"],
        t_art["coarse_ds_y"],
    )
    if not grid_coords:
        return [], np.zeros((0, len(PATCH_FEATURE_NAMES)), dtype=np.float32), []

    baseline = {
        "slide_H_med": float(slide_row["slide_H_med"]),
        "slide_H_iqr": float(slide_row["slide_H_iqr"]),
        "slide_H_q90": float(slide_row["slide_H_q90"]),
        "slide_E_med": float(slide_row["slide_E_med"]),
        "slide_E_iqr": float(slide_row["slide_E_iqr"]),
        "slide_HE_med": float(slide_row["slide_HE_med"]),
        "slide_HE_iqr": float(slide_row["slide_HE_iqr"]),
        "slide_val_med": float(slide_row["slide_val_med"]),
        "slide_val_iqr": float(slide_row["slide_val_iqr"]),
    }

    patches_all = []
    feats_all = []
    kept_coords = []

    with S3WSIReader(
        slide_row["image_uri"], file_size=int(slide_row["image_size_bytes"])
    ) as reader:
        for i in range(0, len(grid_coords), batch_size):
            batch_meta = grid_coords[i : i + batch_size]
            centers = [(m["cx0"], m["cy0"]) for m in batch_meta]
            imgs = reader.read_physical_patches_batch(
                centers,
                target_mpp=DATA_CONFIG["grid_target_mpp"],
                patch_size=DATA_CONFIG["patch_size"],
            )
            for img, meta in zip(imgs, batch_meta):
                fvec = extract_patch_he_features(
                    img, baseline, dist_to_edge_mm=meta["dist_to_edge_mm"]
                )
                patches_all.append(img)
                feats_all.append(fvec)
                kept_coords.append(meta)

    feats_mat = np.stack(feats_all, axis=0).astype(np.float32)

    valid_t = feats_mat[:, 0] >= 0.15
    if valid_t.sum() >= 16:
        idx_H = PATCH_FEATURE_NAMES.index("H_mean")
        idx_Hq90 = PATCH_FEATURE_NAMES.index("H_q90")
        idx_E = PATCH_FEATURE_NAMES.index("E_mean")
        idx_HE = PATCH_FEATURE_NAMES.index("HE_ratio_mean")
        idx_V = PATCH_FEATURE_NAMES.index("val_mean")

        def _slide_z(col_vals, mask):
            q25, q50, q75 = np.percentile(col_vals[mask], [25.0, 50.0, 75.0])
            iqr = max(float(q75 - q25), 0.05)
            return np.clip((col_vals - float(q50)) / iqr, -6.0, 6.0)

        feats_mat[:, PATCH_FEATURE_NAMES.index("H_mean_rel")] = _slide_z(
            feats_mat[:, idx_H], valid_t
        )
        feats_mat[:, PATCH_FEATURE_NAMES.index("H_q90_rel")] = _slide_z(
            feats_mat[:, idx_Hq90], valid_t
        )
        feats_mat[:, PATCH_FEATURE_NAMES.index("E_mean_rel")] = _slide_z(
            feats_mat[:, idx_E], valid_t
        )
        feats_mat[:, PATCH_FEATURE_NAMES.index("HE_ratio_rel")] = _slide_z(
            feats_mat[:, idx_HE], valid_t
        )
        feats_mat[:, PATCH_FEATURE_NAMES.index("val_mean_rel")] = _slide_z(
            feats_mat[:, idx_V], valid_t
        )

    if feature_scaler is not None:
        feats_mat = np.clip(feature_scaler.transform(feats_mat), -6.0, 6.0).astype(
            np.float32
        )

    return patches_all, feats_mat, kept_coords


def extract_fine_crops_for_coords(
    slide_row: dict,
    centers_l0: list,
    target_mpp: float = DATA_CONFIG["fine_target_mpp"],
    patch_size: int = DATA_CONFIG["patch_size"],
) -> list:
    """Stream targeted high-resolution (1.0 um/px) RGB crops for candidate lesion locations."""
    if not centers_l0:
        return []
    with S3WSIReader(
        slide_row["image_uri"], file_size=int(slide_row["image_size_bytes"])
    ) as reader:
        return reader.read_physical_patches_batch(
            centers_l0, target_mpp=target_mpp, patch_size=patch_size
        )


# ==============================================================================
# 6. Manifest Loading, Slide Catalog & Multi-Scale Training Dataset Builder
# ==============================================================================
def load_manifests_strict_splits() -> tuple:
    """Load train.csv and test.csv preserving exact official split isolation."""
    train_full = pd.read_csv(os.path.join(DATA_CONFIG["input_dir"], "train.csv"))
    test_df = pd.read_csv(os.path.join(DATA_CONFIG["input_dir"], "test.csv"))

    train_df = train_full[train_full["split"] == "train"].copy().reset_index(drop=True)
    val_df = (
        train_full[train_full["split"] == "validation"].copy().reset_index(drop=True)
    )
    test_df = test_df.copy().reset_index(drop=True)

    val_clean = val_df[["slide_id", "split", "image_uri", "image_size_bytes"]].copy()
    val_clean["label"] = -1
    val_clean["tumor_type"] = "unseen"
    val_clean["center_id"] = -1
    val_clean["annotation_status"] = "unseen"
    val_clean["annotation_uri"] = ""

    test_clean = test_df[["slide_id", "image_uri", "image_size_bytes"]].copy()
    test_clean["split"] = "test"
    test_clean["label"] = -1
    test_clean["tumor_type"] = "unseen"
    test_clean["center_id"] = -1
    test_clean["annotation_status"] = "unseen"
    test_clean["annotation_uri"] = ""

    train_clean = train_df[
        [
            "slide_id",
            "split",
            "image_uri",
            "image_size_bytes",
            "label",
            "tumor_type",
            "center_id",
            "annotation_status",
            "annotation_uri",
        ]
    ].copy()
    train_clean["annotation_uri"] = train_clean["annotation_uri"].fillna("")

    all_slides = pd.concat(
        [train_clean, val_clean[train_clean.columns], test_clean[train_clean.columns]],
        ignore_index=True,
    )
    print(
        f"[Step 1] Manifests loaded | train={len(train_df)} "
        f"(pos={int((train_df['label']==1).sum())}, partial={int((train_df['annotation_status']=='partial').sum())}) | "
        f"val={len(val_df)} | test={len(test_df)} | total={len(all_slides)}"
    )
    return train_full, all_slides


def _process_single_slide_header_and_tissue(row_dict: dict) -> dict:
    """Worker: read remote TIFF pyramid header & coarse thumbnail tissue mask for one slide."""
    slide_id = row_dict["slide_id"]
    uri = row_dict["image_uri"]
    fsize = int(row_dict["image_size_bytes"])
    mask_path = os.path.join(TISSUE_MASK_DIR, f"{slide_id}.npz")

    with S3WSIReader(uri, file_size=fsize, tile_cache_max=128) as reader:
        meta = reader.meta
        coarse_lv = reader.select_level_for_mpp(DATA_CONFIG["coarse_target_mpp"])
        grid_lv = reader.select_level_for_mpp(DATA_CONFIG["grid_target_mpp"])
        fine_lv = reader.select_level_for_mpp(DATA_CONFIG["fine_target_mpp"])

        coarse_rgb = reader.read_level_image(coarse_lv)
        ch, cw = coarse_rgb.shape[:2]
        max_coarse = 2048
        if max(ch, cw) > max_coarse:
            s = float(max_coarse) / float(max(ch, cw))
            nw, nh = max(64, int(round(cw * s))), max(64, int(round(ch * s)))
            coarse_rgb = cv2.resize(coarse_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
            eff_ds_x = float(meta["width_l0"]) / float(nw)
            eff_ds_y = float(meta["height_l0"]) / float(nh)
        else:
            eff_ds_x = float(coarse_lv["ds_x"])
            eff_ds_y = float(coarse_lv["ds_y"])

        c_mpp_x = meta["mpp_x"] * eff_ds_x
        c_mpp_y = meta["mpp_y"] * eff_ds_y
        dil_mask, core_mask, coarse_H, baseline = build_tissue_mask_and_slide_baseline(
            coarse_rgb, c_mpp_x, c_mpp_y
        )

        np.savez_compressed(
            mask_path,
            dilated_mask=dil_mask,
            core_mask=core_mask,
            coarse_H=np.clip(coarse_H * 100.0, 0, 255).astype(np.uint8),
            coarse_ds_x=np.float32(eff_ds_x),
            coarse_ds_y=np.float32(eff_ds_y),
        )

        rec = dict(row_dict)
        rec.update(
            {
                "width_l0": int(meta["width_l0"]),
                "height_l0": int(meta["height_l0"]),
                "mpp_x": float(meta["mpp_x"]),
                "mpp_y": float(meta["mpp_y"]),
                "mpp_estimated": bool(meta["mpp_estimated"]),
                "num_levels": int(meta["num_levels"]),
                "coarse_level_idx": int(coarse_lv["level"]),
                "grid_level_idx": int(grid_lv["level"]),
                "fine_level_idx": int(fine_lv["level"]),
                "coarse_ds_x": float(eff_ds_x),
                "coarse_ds_y": float(eff_ds_y),
                "levels_json": json.dumps(meta["levels"]),
            }
        )
        rec.update(baseline)
        grid_coords = generate_slide_grid_coords(
            rec, dil_mask, core_mask, eff_ds_x, eff_ds_y
        )
        rec["num_grid_patches"] = int(len(grid_coords))
        return rec


def build_slide_catalog(all_slides_df: pd.DataFrame) -> pd.DataFrame:
    """Parallel remote header inspection & tissue masking across all 399 slides."""
    t0 = time.time()
    rows = all_slides_df.to_dict(orient="records")
    results = [None] * len(rows)
    failed = []

    with ThreadPoolExecutor(max_workers=DATA_CONFIG["io_workers_meta"]) as ex:
        fut_to_idx = {
            ex.submit(_process_single_slide_header_and_tissue, r): i
            for i, r in enumerate(rows)
        }
        for fut in as_completed(fut_to_idx):
            idx = fut_to_idx[fut]
            try:
                results[idx] = fut.result()
            except Exception as exc:
                failed.append((rows[idx]["slide_id"], str(exc)))

    if failed:
        for i, r in enumerate(rows):
            if results[i] is None:
                results[i] = _process_single_slide_header_and_tissue(r)

    catalog_df = pd.DataFrame(results)
    catalog_df.to_parquet(ARTIFACT_PATHS["slide_catalog"], index=False)
    elapsed = time.time() - t0
    print(
        f"[Step 1] Slide catalog & tissue masks built for {len(catalog_df)} slides in {elapsed:.1f}s | "
        f"MPP range=[{catalog_df['mpp_x'].min():.4f}, {catalog_df['mpp_x'].max():.4f}] | "
        f"median tissue={catalog_df['tissue_area_mm2'].median():.1f} mm^2 | "
        f"median grid tokens={int(catalog_df['num_grid_patches'].median())}"
    )
    return catalog_df


def _encode_rgb_jpeg(
    img_rgb: np.ndarray, quality: int = DATA_CONFIG["jpeg_quality"]
) -> bytes:
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def _sample_and_extract_train_slide_patches(slide_row: dict, rng_seed: int) -> tuple:
    """Sample lesion-balanced positives & hard negatives strictly on split == 'train'."""
    assert (
        slide_row["split"] == "train"
    ), "Training patch builder must ONLY touch split == 'train'"
    rng = np.random.default_rng(rng_seed)
    slide_id = slide_row["slide_id"]
    w0, h0 = int(slide_row["width_l0"]), int(slide_row["height_l0"])
    mpp_x, mpp_y = float(slide_row["mpp_x"]), float(slide_row["mpp_y"])
    label = int(slide_row["label"])
    anno_status = str(slide_row["annotation_status"])
    anno_uri = str(slide_row["annotation_uri"])

    t_art = load_slide_tissue_artifacts(slide_id)
    dil_mask = t_art["dilated_mask"]
    core_mask = t_art["core_mask"]
    coarse_H = t_art["coarse_H"].astype(np.float32) / 100.0
    c_ds_x = t_art["coarse_ds_x"]
    c_ds_y = t_art["coarse_ds_y"]
    mh, mw = core_mask.shape[:2]
    dist_map_mm = compute_distance_to_edge_mm(core_mask, mpp_x * c_ds_x, mpp_y * c_ds_y)

    grid_fov_um = float(DATA_CONFIG["patch_size"]) * float(
        DATA_CONFIG["grid_target_mpp"]
    )
    fine_fov_um = float(DATA_CONFIG["patch_size"]) * float(
        DATA_CONFIG["fine_target_mpp"]
    )
    safety_fov_um = grid_fov_um + 2.0 * float(DATA_CONFIG["neg_safety_margin_um"])

    xml_data = None
    lesions = []
    seen_groups = []
    candidates = []

    if label == 1 and anno_uri:
        xml_data = fetch_and_parse_train_xml(anno_uri, slide_row["split"])
        seen_groups = xml_data["seen_groups"]
        lesions, cc_map, l_ds_x, l_ds_y = analyze_train_lesions(
            xml_data, w0, h0, mpp_x, mpp_y
        )

        anno_save_path = os.path.join(TRAIN_ANNO_DIR, f"{slide_id}.pkl")
        with open(anno_save_path, "wb") as f:
            pickle.dump(
                {
                    "slide_id": slide_id,
                    "annotation_status": anno_status,
                    "lesions": lesions,
                    "xml_data": xml_data,
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

        pos_cands = []
        kernel3 = np.ones((3, 3), dtype=np.uint8)
        for les in lesions:
            l_cls = les["lesion_class"]
            cc_id = les["mask_cc_id"]
            if l_cls == "micro":
                n_target = DATA_CONFIG["pos_per_micro_lesion"]
                s_weight = 2.0
            elif l_cls == "macro":
                n_target = DATA_CONFIG["pos_per_macro_lesion"]
                s_weight = 1.0
            else:
                n_target = DATA_CONFIG["pos_per_itc_lesion"]
                s_weight = 0.5

            les_bin = (cc_map == cc_id).astype(np.uint8)
            eroded = cv2.erode(les_bin, kernel3, iterations=1)
            bnd_bin = (les_bin > 0) & (eroded == 0)

            all_ys, all_xs = np.where(les_bin > 0)
            bnd_ys, bnd_xs = np.where(bnd_bin)
            if len(all_ys) == 0:
                continue

            n_bnd = (
                min(len(bnd_ys), int(round(n_target * 0.45))) if len(bnd_ys) > 0 else 0
            )
            n_int = n_target - n_bnd

            chosen_pts = []
            if n_bnd > 0:
                b_idx = rng.choice(
                    len(bnd_ys), size=n_bnd, replace=(len(bnd_ys) < n_bnd)
                )
                for idx in b_idx:
                    chosen_pts.append((bnd_xs[idx], bnd_ys[idx], "pos_boundary"))
            if n_int > 0:
                i_idx = rng.choice(
                    len(all_ys), size=n_int, replace=(len(all_ys) < n_int)
                )
                for idx in i_idx:
                    chosen_pts.append((all_xs[idx], all_ys[idx], "pos_interior"))

            for px, py, src in chosen_pts:
                jitter_x = rng.uniform(-0.5, 0.5) * l_ds_x
                jitter_y = rng.uniform(-0.5, 0.5) * l_ds_y
                cx0 = float(np.clip((px + 0.5) * l_ds_x + jitter_x, 0, w0 - 1))
                cy0 = float(np.clip((py + 0.5) * l_ds_y + jitter_y, 0, h0 - 1))
                pos_cands.append(
                    {
                        "cx0": cx0,
                        "cy0": cy0,
                        "sample_source": src,
                        "lesion_class": l_cls,
                        "sample_weight": s_weight,
                    }
                )

        max_pos = DATA_CONFIG["max_pos_per_slide"]
        if len(pos_cands) > max_pos:
            micro_c = [c for c in pos_cands if c["lesion_class"] == "micro"]
            other_c = [c for c in pos_cands if c["lesion_class"] != "micro"]
            rng.shuffle(micro_c)
            rng.shuffle(other_c)
            keep_micro = micro_c[: min(len(micro_c), int(max_pos * 0.65))]
            rem = max_pos - len(keep_micro)
            pos_cands = keep_micro + other_c[:rem]
        candidates.extend(pos_cands)

    # Negative sampling ONLY on normal slides or complete-annotation tumor slides
    if label == 0 or (label == 1 and anno_status == "complete"):
        n_neg_target = (
            DATA_CONFIG["neg_per_normal_slide"]
            if label == 0
            else DATA_CONFIG["neg_per_complete_tumor_slide"]
        )
        tissue_ys, tissue_xs = np.where(core_mask > 0)
        if len(tissue_ys) == 0:
            tissue_ys, tissue_xs = np.where(dil_mask > 0)

        if len(tissue_ys) > 0:
            h_tissue = coarse_H[tissue_ys, tissue_xs]
            d_tissue = dist_map_mm[tissue_ys, tissue_xs]

            h_thr = float(np.percentile(h_tissue, 78.0))
            hard_idx = np.where(h_tissue >= h_thr)[0]
            edge_idx = np.where(d_tissue <= 0.35)[0]

            n_hard = int(round(n_neg_target * 0.45))
            n_edge = int(round(n_neg_target * 0.15))
            n_unif = n_neg_target - n_hard - n_edge

            neg_pools = [
                (
                    hard_idx if len(hard_idx) > 0 else np.arange(len(tissue_ys)),
                    n_hard,
                    "neg_hard_H",
                    1.3,
                ),
                (
                    edge_idx if len(edge_idx) > 0 else np.arange(len(tissue_ys)),
                    n_edge,
                    "neg_edge",
                    1.15,
                ),
                (np.arange(len(tissue_ys)), n_unif, "neg_uniform", 1.0),
            ]

            for pool, n_req, src, sw in neg_pools:
                if n_req <= 0 or len(pool) == 0:
                    continue
                draws = n_req * (2 if label == 1 else 1)
                picked = rng.choice(pool, size=draws, replace=(len(pool) < draws))
                accepted = 0
                for p_i in picked:
                    if accepted >= n_req:
                        break
                    tx, ty = int(tissue_xs[p_i]), int(tissue_ys[p_i])
                    cx0 = float(
                        np.clip((tx + rng.uniform(0.0, 1.0)) * c_ds_x, 0, w0 - 1)
                    )
                    cy0 = float(
                        np.clip((ty + rng.uniform(0.0, 1.0)) * c_ds_y, 0, h0 - 1)
                    )
                    if label == 1 and xml_data is not None:
                        s_frac, _ = evaluate_patch_tumor_label(
                            cx0,
                            cy0,
                            safety_fov_um,
                            mpp_x,
                            mpp_y,
                            xml_data,
                            raster_res=32,
                        )
                        if s_frac > 0.0:
                            continue
                    candidates.append(
                        {
                            "cx0": cx0,
                            "cy0": cy0,
                            "sample_source": src,
                            "lesion_class": "negative",
                            "sample_weight": sw,
                        }
                    )
                    accepted += 1

    if not candidates:
        return [], [], seen_groups, len(lesions)

    baseline = {
        "slide_H_med": float(slide_row["slide_H_med"]),
        "slide_H_iqr": float(slide_row["slide_H_iqr"]),
        "slide_H_q90": float(slide_row["slide_H_q90"]),
        "slide_E_med": float(slide_row["slide_E_med"]),
        "slide_E_iqr": float(slide_row["slide_E_iqr"]),
        "slide_HE_med": float(slide_row["slide_HE_med"]),
        "slide_HE_iqr": float(slide_row["slide_HE_iqr"]),
        "slide_val_med": float(slide_row["slide_val_med"]),
        "slide_val_iqr": float(slide_row["slide_val_iqr"]),
    }

    centers = [(c["cx0"], c["cy0"]) for c in candidates]
    with S3WSIReader(
        slide_row["image_uri"], file_size=int(slide_row["image_size_bytes"])
    ) as reader:
        grid_imgs = reader.read_physical_patches_batch(
            centers,
            target_mpp=DATA_CONFIG["grid_target_mpp"],
            patch_size=DATA_CONFIG["patch_size"],
        )
        fine_imgs = reader.read_physical_patches_batch(
            centers,
            target_mpp=DATA_CONFIG["fine_target_mpp"],
            patch_size=DATA_CONFIG["patch_size"],
        )

    records = []
    jpeg_pairs = []
    min_tfrac = DATA_CONFIG["min_patch_tissue_frac"]

    for cand, g_img, f_img in zip(candidates, grid_imgs, fine_imgs):
        cx0, cy0 = cand["cx0"], cand["cy0"]
        mx = int(np.clip(cx0 / c_ds_x, 0, mw - 1))
        my = int(np.clip(cy0 / c_ds_y, 0, mh - 1))
        d_edge = float(dist_map_mm[my, mx])

        feats = extract_patch_he_features(g_img, baseline, dist_to_edge_mm=d_edge)
        is_pos_src = cand["sample_source"].startswith("pos_")
        if feats[0] < (0.03 if is_pos_src else min_tfrac):
            continue

        if label == 1 and xml_data is not None:
            g_frac, g_ctr = evaluate_patch_tumor_label(
                cx0, cy0, grid_fov_um, mpp_x, mpp_y, xml_data
            )
            f_frac, f_ctr = evaluate_patch_tumor_label(
                cx0, cy0, fine_fov_um, mpp_x, mpp_y, xml_data
            )
            if (
                is_pos_src
                and g_frac < 0.02
                and f_frac < 0.02
                and g_ctr == 0
                and f_ctr == 0
            ):
                continue
            target_bin = int(
                (g_ctr == 1) or (f_ctr == 1) or (f_frac >= 0.20) or (g_frac >= 0.25)
            )
            if (not is_pos_src) and target_bin == 1:
                continue
        else:
            g_frac, f_frac, target_bin = 0.0, 0.0, 0

        g_jpg = _encode_rgb_jpeg(g_img)
        f_jpg = _encode_rgb_jpeg(f_img)

        rec = {
            "slide_id": slide_id,
            "center_id": int(slide_row["center_id"]),
            "slide_label": label,
            "annotation_status": anno_status,
            "cx0": cx0,
            "cy0": cy0,
            "sample_source": cand["sample_source"],
            "lesion_class": cand["lesion_class"],
            "sample_weight": float(cand["sample_weight"]),
            "target_bin": int(target_bin),
            "target_grid_frac": float(g_frac),
            "target_fine_frac": float(f_frac),
        }
        for fname, fval in zip(PATCH_FEATURE_NAMES, feats):
            rec[fname] = float(fval)

        records.append(rec)
        jpeg_pairs.append((g_jpg, f_jpg))

    return records, jpeg_pairs, seen_groups, len(lesions)


def build_training_patch_dataset(catalog_df: pd.DataFrame) -> tuple:
    """Build multi-scale training patch dataset strictly on split == 'train' and fit RobustScaler."""
    t0 = time.time()
    train_cat = catalog_df[catalog_df["split"] == "train"].copy().reset_index(drop=True)
    assert len(train_cat) == 216, f"Expected 216 train slides, got {len(train_cat)}"

    rows = train_cat.to_dict(orient="records")
    all_records = []
    all_groups = set()
    total_lesions = 0

    bin_path = ARTIFACT_PATHS["train_patches_bin"]
    with open(bin_path, "wb") as bin_fp:
        with ThreadPoolExecutor(max_workers=DATA_CONFIG["io_workers_patches"]) as ex:
            fut_to_row = {
                ex.submit(_sample_and_extract_train_slide_patches, r, SEED + i * 97): r
                for i, r in enumerate(rows)
            }
            for fut in as_completed(fut_to_row):
                row_info = fut_to_row[fut]
                try:
                    recs, jpgs, groups, n_les = fut.result()
                except Exception:
                    recs, jpgs, groups, n_les = _sample_and_extract_train_slide_patches(
                        row_info, SEED + 99991
                    )
                all_groups.update(groups)
                total_lesions += n_les
                for rec, (g_jpg, f_jpg) in zip(recs, jpgs):
                    g_off = bin_fp.tell()
                    bin_fp.write(g_jpg)
                    g_len = len(g_jpg)

                    f_off = bin_fp.tell()
                    bin_fp.write(f_jpg)
                    f_len = len(f_jpg)

                    rec["grid_jpg_offset"] = int(g_off)
                    rec["grid_jpg_length"] = int(g_len)
                    rec["fine_jpg_offset"] = int(f_off)
                    rec["fine_jpg_length"] = int(f_len)
                    all_records.append(rec)

    manifest_df = pd.DataFrame(all_records)
    manifest_df = manifest_df.sort_values(["slide_id", "cx0", "cy0"]).reset_index(
        drop=True
    )

    raw_feat_mat = manifest_df[PATCH_FEATURE_NAMES].to_numpy(dtype=np.float32)
    raw_feat_mat = np.nan_to_num(raw_feat_mat, nan=0.0, posinf=6.0, neginf=-6.0)
    scaler = RobustScaler(quantile_range=(10.0, 90.0))
    scaled_feat_mat = np.clip(scaler.fit_transform(raw_feat_mat), -6.0, 6.0).astype(
        np.float32
    )

    for j, fname in enumerate(PATCH_FEATURE_NAMES):
        manifest_df[f"scaled_{fname}"] = scaled_feat_mat[:, j]

    manifest_df.to_parquet(ARTIFACT_PATHS["train_patches_manifest"], index=False)
    with open(ARTIFACT_PATHS["feature_scaler"], "wb") as f:
        pickle.dump(
            {
                "scaler": scaler,
                "feature_names": PATCH_FEATURE_NAMES,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    elapsed = time.time() - t0
    pos_cnt = int((manifest_df["target_bin"] == 1).sum())
    neg_cnt = int((manifest_df["target_bin"] == 0).sum())
    micro_cnt = int((manifest_df["lesion_class"] == "micro").sum())
    macro_cnt = int((manifest_df["lesion_class"] == "macro").sum())
    bin_mb = os.path.getsize(bin_path) / (1024.0 * 1024.0)
    print(
        f"[Step 1] Train multi-scale patches extracted in {elapsed:.1f}s | "
        f"total={len(manifest_df)} (pos={pos_cnt}, neg={neg_cnt}, micro={micro_cnt}, macro={macro_cnt}) | "
        f"slides={manifest_df['slide_id'].nunique()}/216 | lesions={total_lesions} | "
        f"XML groups={sorted(all_groups)} | shard={bin_mb:.1f} MB"
    )
    return manifest_df, scaler


# ==============================================================================
# 7. Histopathology Stain Augmentation & PyTorch Dataset
# ==============================================================================
class PathologyStainAugmentor:
    """Joint D4 dihedral symmetry + Optical-Density H&E stain jitter + mild scanner blur."""

    def __init__(self, p_stain: float = 0.75, p_blur: float = 0.15):
        self.p_stain = float(p_stain)
        self.p_blur = float(p_blur)

    def _apply_od_stain_jitter(
        self, img: np.ndarray, alpha: np.ndarray, beta: np.ndarray
    ) -> np.ndarray:
        od = -np.log10((img.astype(np.float32) + 1.0) / 256.0)
        stains = np.tensordot(od, _HE_DECONV_MATRIX.T, axes=([-1], [0]))
        stains = stains * alpha[None, None, :] + beta[None, None, :]
        stains = np.clip(stains, 0.0, 2.8)
        od_new = np.tensordot(stains, _HE_STAIN_MATRIX.T, axes=([-1], [0]))
        rgb_new = 256.0 * np.power(10.0, -np.clip(od_new, 0.0, 2.5)) - 1.0
        return np.clip(rgb_new, 0.0, 255.0).astype(np.uint8)

    def __call__(self, img_grid: np.ndarray, img_fine: np.ndarray = None):
        k = random.randint(0, 3)
        hflip = random.random() < 0.5
        vflip = random.random() < 0.5

        def _geom(x):
            if k:
                x = np.rot90(x, k)
            if hflip:
                x = np.fliplr(x)
            if vflip:
                x = np.flipud(x)
            return np.ascontiguousarray(x)

        img_grid = _geom(img_grid)
        if img_fine is not None:
            img_fine = _geom(img_fine)

        if random.random() < self.p_stain:
            alpha = np.array(
                [
                    random.uniform(0.80, 1.22),
                    random.uniform(0.80, 1.22),
                    random.uniform(0.90, 1.10),
                ],
                dtype=np.float32,
            )
            beta = np.array(
                [
                    random.uniform(-0.04, 0.04),
                    random.uniform(-0.04, 0.04),
                    random.uniform(-0.02, 0.02),
                ],
                dtype=np.float32,
            )
            img_grid = self._apply_od_stain_jitter(img_grid, alpha, beta)
            if img_fine is not None:
                img_fine = self._apply_od_stain_jitter(img_fine, alpha, beta)

        if random.random() < self.p_blur:
            img_grid = cv2.GaussianBlur(
                img_grid, (3, 3), sigmaX=random.uniform(0.4, 0.9)
            )
            if img_fine is not None:
                img_fine = cv2.GaussianBlur(
                    img_fine, (3, 3), sigmaX=random.uniform(0.4, 0.9)
                )

        return (img_grid, img_fine) if img_fine is not None else img_grid


def rgb_to_model_tensor(img_rgb: np.ndarray) -> torch.Tensor:
    """Normalize RGB uint8 image with ImageNet statistics into CHW float32 tensor."""
    x = img_rgb.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.transpose(x, (2, 0, 1)).copy())


def _patches_rgb_to_tensor(rgb_list: list) -> torch.Tensor:
    """Vectorized ImageNet normalization matching rgb_to_model_tensor."""
    arr = np.stack(rgb_list, axis=0).astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN[None, None, None, :]) / IMAGENET_STD[None, None, None, :]
    return torch.from_numpy(np.ascontiguousarray(np.transpose(arr, (0, 3, 1, 2))))


class MultiScalePatchDataset(Dataset):
    """Local JPEG-sharded PyTorch Dataset returning paired multi-scale views & 28 H&E features."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        bin_path: str = ARTIFACT_PATHS["train_patches_bin"],
        augment: bool = False,
    ):
        self.df = manifest_df.reset_index(drop=True)
        self.bin_path = bin_path
        self.augmentor = PathologyStainAugmentor() if augment else None
        self._fp = None

        self.g_offs = self.df["grid_jpg_offset"].to_numpy(dtype=np.int64)
        self.g_lens = self.df["grid_jpg_length"].to_numpy(dtype=np.int64)
        self.f_offs = self.df["fine_jpg_offset"].to_numpy(dtype=np.int64)
        self.f_lens = self.df["fine_jpg_length"].to_numpy(dtype=np.int64)

        scaled_cols = [f"scaled_{c}" for c in PATCH_FEATURE_NAMES]
        self.features = self.df[scaled_cols].to_numpy(dtype=np.float32)
        self.target_bin = self.df["target_bin"].to_numpy(dtype=np.float32)
        self.target_g_frac = self.df["target_grid_frac"].to_numpy(dtype=np.float32)
        self.target_f_frac = self.df["target_fine_frac"].to_numpy(dtype=np.float32)
        self.weights = self.df["sample_weight"].to_numpy(dtype=np.float32)

    def __len__(self) -> int:
        return len(self.df)

    def _decode_jpg(self, offset: int, length: int) -> np.ndarray:
        if self._fp is None:
            self._fp = open(self.bin_path, "rb")
        self._fp.seek(int(offset))
        raw = self._fp.read(int(length))
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def __getitem__(self, idx: int) -> dict:
        img_grid = self._decode_jpg(self.g_offs[idx], self.g_lens[idx])
        img_fine = self._decode_jpg(self.f_offs[idx], self.f_lens[idx])

        if self.augmentor is not None:
            img_grid, img_fine = self.augmentor(img_grid, img_fine)

        return {
            "img_grid": rgb_to_model_tensor(img_grid),
            "img_fine": rgb_to_model_tensor(img_fine),
            "features": torch.from_numpy(self.features[idx]),
            "target_bin": torch.tensor(self.target_bin[idx], dtype=torch.float32),
            "target_grid_frac": torch.tensor(
                self.target_g_frac[idx], dtype=torch.float32
            ),
            "target_fine_frac": torch.tensor(
                self.target_f_frac[idx], dtype=torch.float32
            ),
            "weight": torch.tensor(self.weights[idx], dtype=torch.float32),
        }

    def __del__(self):
        if getattr(self, "_fp", None) is not None:
            try:
                self._fp.close()
            except Exception:
                pass


# ==============================================================================
# 8. Step 2 Models: MultiScalePatchEncoder, SlideContext2DSpatialTransformer, LGBM
# ==============================================================================
class DropPath(nn.Module):
    """Stochastic Depth per sample for residual branches."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        mask = rand.floor_()
        return x.div(keep_prob) * mask


class ModelEMA:
    """Exponential Moving Average of model parameters for robust cross-center generalization."""

    def __init__(self, model: nn.Module, decay: float = 0.996):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)
        self.num_updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        eff_decay = min(
            self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates)
        )
        msd = model.state_dict()
        for k, ema_v in self.module.state_dict().items():
            model_v = msd[k].detach()
            if ema_v.dtype.is_floating_point:
                ema_v.mul_(eff_decay).add_(model_v, alpha=1.0 - eff_decay)
            else:
                ema_v.copy_(model_v)


def asymmetric_focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma_pos: float = 1.0,
    gamma_neg: float = 2.5,
    label_smoothing: float = 0.0,
    pos_weight: float = 1.0,
) -> torch.Tensor:
    """Numerically stable Asymmetric Focal BCE (per-element, unreduced)."""
    logits = logits.float()
    targets = targets.float()
    if label_smoothing > 0.0:
        smooth_targets = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing
    else:
        smooth_targets = targets

    bce = F.binary_cross_entropy_with_logits(logits, smooth_targets, reduction="none")
    probs = torch.sigmoid(logits).detach()
    pt = targets * probs + (1.0 - targets) * (1.0 - probs)
    gamma = targets * gamma_pos + (1.0 - targets) * gamma_neg
    focal_factor = torch.pow((1.0 - pt).clamp(min=1e-6, max=1.0), gamma)

    if pos_weight != 1.0:
        w_cls = targets * float(pos_weight) + (1.0 - targets)
        focal_factor = focal_factor * w_cls

    return focal_factor * bce


def _create_pretrained_backbone(cfg: dict) -> tuple:
    """Instantiate ImageNet-22k pretrained ConvNeXt-Tiny backbone with clean fallback."""
    candidates = [cfg["backbone_name"]] + [
        b
        for b in MODEL_CONFIG["pretrained_provenance"]["fallback_backbones"]
        if b != cfg["backbone_name"]
    ]
    last_err = None
    for name in candidates:
        try:
            backbone = timm.create_model(
                name,
                pretrained=True,
                num_classes=0,
                global_pool="avg",
                drop_path_rate=cfg["drop_path_rate"],
            )
            return backbone, name
        except Exception as exc:
            last_err = exc
    raise RuntimeError(
        f"Failed to load pretrained backbone from {candidates}: {last_err}"
    )


class TabularFiLMModulator(nn.Module):
    """Encodes 28 H&E OD & slide-relative features into bounded FiLM (gamma, beta) modulation."""

    def __init__(
        self,
        num_tab_features: int,
        hidden_dim: int = 128,
        embed_dim: int = 256,
        dropout: float = 0.20,
    ):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(num_tab_features),
            nn.Linear(num_tab_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.to_film = nn.Linear(hidden_dim, embed_dim * 2)
        nn.init.zeros_(self.to_film.weight)
        nn.init.zeros_(self.to_film.bias)

    def forward(self, visual_emb: torch.Tensor, tab_feats: torch.Tensor) -> tuple:
        tab_emb = self.encoder(tab_feats)
        gamma_raw, beta_raw = self.to_film(tab_emb).chunk(2, dim=-1)
        gamma = 1.0 + 0.5 * torch.tanh(gamma_raw)
        beta = 0.5 * torch.tanh(beta_raw)
        modulated = visual_emb * gamma + beta
        return modulated, tab_emb


class MultiScalePatchEncoder(nn.Module):
    """Dual-resolution ConvNeXt-Tiny + H&E FiLM patch encoder with Cross-Scale Gated Fusion."""

    def __init__(self, cfg: dict = None):
        super().__init__()
        cfg = cfg or MODEL_CONFIG["patch_model"]
        self.cfg = cfg
        self.embed_dim = int(cfg["embed_dim"])
        self.tab_hidden = int(cfg["tab_hidden_dim"])
        drop = float(cfg["drop_rate"])

        self.backbone, self.loaded_backbone_name = _create_pretrained_backbone(cfg)
        vis_dim = int(self.backbone.num_features)

        self.grid_proj = nn.Sequential(
            nn.LayerNorm(vis_dim),
            nn.Dropout(drop),
            nn.Linear(vis_dim, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
            nn.GELU(),
        )
        self.fine_proj = nn.Sequential(
            nn.LayerNorm(vis_dim),
            nn.Dropout(drop),
            nn.Linear(vis_dim, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
            nn.GELU(),
        )

        self.grid_film = TabularFiLMModulator(
            num_tab_features=int(cfg["num_tab_features"]),
            hidden_dim=self.tab_hidden,
            embed_dim=self.embed_dim,
            dropout=drop * 0.8,
        )
        self.fine_film = TabularFiLMModulator(
            num_tab_features=int(cfg["num_tab_features"]),
            hidden_dim=self.tab_hidden,
            embed_dim=self.embed_dim,
            dropout=drop * 0.8,
        )

        self.grid_cls_head = nn.Sequential(
            nn.Dropout(drop), nn.Linear(self.embed_dim, 1)
        )
        self.grid_frac_head = nn.Sequential(
            nn.Dropout(drop), nn.Linear(self.embed_dim, 1)
        )
        self.fine_cls_head = nn.Sequential(
            nn.Dropout(drop), nn.Linear(self.embed_dim, 1)
        )
        self.fine_frac_head = nn.Sequential(
            nn.Dropout(drop), nn.Linear(self.embed_dim, 1)
        )

        fusion_in = self.embed_dim * 4 + self.tab_hidden
        self.cross_scale_gate = nn.Sequential(
            nn.LayerNorm(fusion_in),
            nn.Linear(fusion_in, self.embed_dim),
            nn.Sigmoid(),
        )
        self.cross_scale_mlp = nn.Sequential(
            nn.LayerNorm(fusion_in),
            nn.Dropout(drop),
            nn.Linear(fusion_in, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
            nn.GELU(),
        )
        self.joint_cls_head = nn.Sequential(
            nn.Dropout(drop), nn.Linear(self.embed_dim, 1)
        )

    def encode_grid(self, img_grid: torch.Tensor, tab_feats: torch.Tensor) -> dict:
        vis_g = self.backbone(img_grid)
        proj_g = self.grid_proj(vis_g)
        grid_emb, tab_emb = self.grid_film(proj_g, tab_feats)
        grid_logit = self.grid_cls_head(grid_emb).squeeze(-1)
        grid_frac_logit = self.grid_frac_head(grid_emb).squeeze(-1)
        return {
            "grid_emb": grid_emb,
            "grid_tab_emb": tab_emb,
            "grid_logit": grid_logit,
            "grid_frac_logit": grid_frac_logit,
        }

    def encode_fine(self, img_fine: torch.Tensor, tab_feats: torch.Tensor) -> dict:
        vis_f = self.backbone(img_fine)
        proj_f = self.fine_proj(vis_f)
        fine_emb, tab_emb = self.fine_film(proj_f, tab_feats)
        fine_logit = self.fine_cls_head(fine_emb).squeeze(-1)
        fine_frac_logit = self.fine_frac_head(fine_emb).squeeze(-1)
        return {
            "fine_emb": fine_emb,
            "fine_tab_emb": tab_emb,
            "fine_logit": fine_logit,
            "fine_frac_logit": fine_frac_logit,
        }

    def fuse_multiscale(
        self,
        grid_emb: torch.Tensor,
        fine_emb: torch.Tensor,
        tab_emb: torch.Tensor,
    ) -> dict:
        fused_in = torch.cat(
            [
                grid_emb,
                fine_emb,
                grid_emb * fine_emb,
                torch.abs(grid_emb - fine_emb),
                tab_emb,
            ],
            dim=-1,
        )
        gate = self.cross_scale_gate(fused_in)
        base_mix = gate * fine_emb + (1.0 - gate) * grid_emb
        joint_emb = base_mix + self.cross_scale_mlp(fused_in)
        joint_logit = self.joint_cls_head(joint_emb).squeeze(-1)
        return {
            "joint_emb": joint_emb,
            "joint_logit": joint_logit,
        }

    def forward(
        self,
        img_grid: torch.Tensor,
        img_fine: torch.Tensor,
        tab_feats: torch.Tensor,
    ) -> dict:
        b = img_grid.shape[0]
        both_vis = self.backbone(torch.cat([img_grid, img_fine], dim=0))
        vis_g, vis_f = both_vis[:b], both_vis[b:]

        grid_emb, tab_g = self.grid_film(self.grid_proj(vis_g), tab_feats)
        fine_emb, tab_f = self.fine_film(self.fine_proj(vis_f), tab_feats)
        tab_comb = 0.5 * (tab_g + tab_f)

        grid_logit = self.grid_cls_head(grid_emb).squeeze(-1)
        grid_frac_logit = self.grid_frac_head(grid_emb).squeeze(-1)
        fine_logit = self.fine_cls_head(fine_emb).squeeze(-1)
        fine_frac_logit = self.fine_frac_head(fine_emb).squeeze(-1)

        fused = self.fuse_multiscale(grid_emb, fine_emb, tab_comb)
        return {
            "joint_logit": fused["joint_logit"],
            "grid_logit": grid_logit,
            "fine_logit": fine_logit,
            "grid_frac_logit": grid_frac_logit,
            "fine_frac_logit": fine_frac_logit,
            "grid_emb": grid_emb,
            "fine_emb": fine_emb,
            "joint_emb": fused["joint_emb"],
        }


class MultiScalePatchLoss(nn.Module):
    """Lesion-weighted Asymmetric Focal BCE + Continuous Tumor-Fraction Soft BCE loss."""

    def __init__(self, cfg: dict = None):
        super().__init__()
        cfg = cfg or MODEL_CONFIG["patch_model"]
        self.gamma_pos = float(cfg["gamma_pos"])
        self.gamma_neg = float(cfg["gamma_neg"])
        self.label_smoothing = float(cfg["label_smoothing"])
        self.w_joint_cls = float(cfg["w_joint_cls"])
        self.w_grid_cls = float(cfg["w_grid_cls"])
        self.w_fine_cls = float(cfg["w_fine_cls"])
        self.w_grid_frac = float(cfg["w_grid_frac"])
        self.w_fine_frac = float(cfg["w_fine_frac"])
        self.w_scale_consist = float(cfg["w_scale_consist"])

    def forward(
        self,
        outputs: dict,
        target_bin: torch.Tensor,
        target_grid_frac: torch.Tensor,
        target_fine_frac: torch.Tensor,
        sample_weight: torch.Tensor = None,
    ) -> tuple:
        if sample_weight is None:
            w = torch.ones_like(target_bin, dtype=torch.float32)
        else:
            w = sample_weight.float().clamp(min=0.1)
        w_norm = w / (w.mean().clamp(min=1e-6))

        loss_joint = (
            asymmetric_focal_bce_with_logits(
                outputs["joint_logit"],
                target_bin,
                self.gamma_pos,
                self.gamma_neg,
                self.label_smoothing,
            )
            * w_norm
        ).mean()

        loss_grid = (
            asymmetric_focal_bce_with_logits(
                outputs["grid_logit"],
                target_bin,
                self.gamma_pos,
                self.gamma_neg,
                self.label_smoothing,
            )
            * w_norm
        ).mean()

        loss_fine = (
            asymmetric_focal_bce_with_logits(
                outputs["fine_logit"],
                target_bin,
                self.gamma_pos,
                self.gamma_neg,
                self.label_smoothing,
            )
            * w_norm
        ).mean()

        loss_g_frac = (
            F.binary_cross_entropy_with_logits(
                outputs["grid_frac_logit"].float(),
                target_grid_frac.float().clamp(0.0, 1.0),
                reduction="none",
            )
            * w_norm
        ).mean()

        loss_f_frac = (
            F.binary_cross_entropy_with_logits(
                outputs["fine_frac_logit"].float(),
                target_fine_frac.float().clamp(0.0, 1.0),
                reduction="none",
            )
            * w_norm
        ).mean()

        agree_mask = (
            torch.abs(target_grid_frac.float() - target_fine_frac.float()) < 0.25
        ).float()
        p_grid = torch.sigmoid(outputs["grid_logit"].float())
        p_fine = torch.sigmoid(outputs["fine_logit"].float())
        loss_consist = (
            F.smooth_l1_loss(p_grid, p_fine, reduction="none") * agree_mask
        ).sum() / agree_mask.sum().clamp(min=1.0)

        total_loss = (
            self.w_joint_cls * loss_joint
            + self.w_grid_cls * loss_grid
            + self.w_fine_cls * loss_fine
            + self.w_grid_frac * loss_g_frac
            + self.w_fine_frac * loss_f_frac
            + self.w_scale_consist * loss_consist
        )
        metrics = {
            "loss_total": float(total_loss.detach().item()),
            "loss_joint": float(loss_joint.detach().item()),
            "loss_grid": float(loss_grid.detach().item()),
            "loss_fine": float(loss_fine.detach().item()),
        }
        return total_loss, metrics


class Fourier2DPositionalEncoding(nn.Module):
    """Continuous physical-coordinate (mm) 2D Fourier Positional Encoding."""

    def __init__(self, d_model: int, num_bands: int = 12):
        super().__init__()
        freqs = torch.exp(
            torch.linspace(
                math.log(0.04), math.log(4.0), num_bands, dtype=torch.float32
            )
        )
        self.register_buffer("freqs", freqs, persistent=True)
        in_dim = 2 + 4 * num_bands
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, coords_mm: torch.Tensor) -> torch.Tensor:
        angles = (
            coords_mm.unsqueeze(-1) * self.freqs.view(1, 1, 1, -1) * (2.0 * math.pi)
        )
        sin_feat = torch.sin(angles).flatten(-2)
        cos_feat = torch.cos(angles).flatten(-2)
        scaled_raw = coords_mm / 10.0
        pos_in = torch.cat([scaled_raw, sin_feat, cos_feat], dim=-1)
        return self.proj(pos_in)


class SpatialDistanceAttention(nn.Module):
    """Multi-Head Self-Attention with learnable per-head physical-distance decay bias."""

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 6,
        attn_drop: float = 0.15,
        proj_drop: float = 0.20,
    ):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(d_model, d_model * 3, bias=True)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

        init_alphas = np.geomspace(2.5, 0.02, num=n_heads).astype(np.float32)
        init_alphas[-1] = 0.005
        raw_init = np.log(np.expm1(np.clip(init_alphas, 1e-4, 10.0)))
        self.raw_alpha = nn.Parameter(torch.tensor(raw_init, dtype=torch.float32))

    def forward(
        self,
        x: torch.Tensor,
        log_dist_mm: torch.Tensor,
        pad_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        B, N, D = x.shape
        orig_dtype = x.dtype

        qkv = self.qkv(x).reshape(B, N, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
        alpha = F.softplus(self.raw_alpha).view(1, self.n_heads, 1, 1)
        scores = scores - alpha * log_dist_mm.float().unsqueeze(1)

        if pad_mask is not None:
            scores = scores.masked_fill(pad_mask[:, None, None, :], -1e9)

        attn = F.softmax(scores, dim=-1)
        if pad_mask is not None:
            valid_q = (~pad_mask).float()[:, None, :, None]
            attn = attn * valid_q
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, v.float()).to(orig_dtype)
        out = out.transpose(1, 2).reshape(B, N, D)
        out = self.proj_drop(self.proj(out))
        return out


class SpatialTransformerBlock(nn.Module):
    """Pre-LayerNorm Spatial-Distance-Biased Transformer Encoder Block."""

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 6,
        ffn_mult: float = 2.5,
        dropout: float = 0.25,
        drop_path: float = 0.15,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = SpatialDistanceAttention(
            d_model=d_model,
            n_heads=n_heads,
            attn_drop=dropout * 0.6,
            proj_drop=dropout,
        )
        self.drop_path1 = DropPath(drop_path)

        hidden_ffn = int(round(d_model * ffn_mult))
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_ffn),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_ffn, d_model),
            nn.Dropout(dropout),
        )
        self.drop_path2 = DropPath(drop_path)

    def forward(
        self,
        x: torch.Tensor,
        log_dist_mm: torch.Tensor,
        pad_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        x = x + self.drop_path1(self.attn(self.norm1(x), log_dist_mm, pad_mask))
        x = x + self.drop_path2(self.ffn(self.norm2(x)))
        if pad_mask is not None:
            x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        return x


class SlideContext2DSpatialTransformer(nn.Module):
    """Whole-slide 2D Spatial-Context Transformer with Gated-Attention MIL head."""

    def __init__(self, cfg: dict = None):
        super().__init__()
        cfg = cfg or MODEL_CONFIG["slide_model"]
        self.cfg = cfg
        d_model = int(cfg["d_model"])
        drop = float(cfg["dropout"])

        in_dim = int(cfg["embed_dim"]) + int(cfg["num_tab_features"]) + 3
        self.input_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(drop * 0.6),
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(drop),
        )
        self.pos_enc = Fourier2DPositionalEncoding(
            d_model=d_model, num_bands=int(cfg["fourier_num_bands"])
        )

        n_layers = int(cfg["n_layers"])
        dpr = np.linspace(0.05, float(cfg["drop_path_rate"]), n_layers).tolist()
        self.blocks = nn.ModuleList(
            [
                SpatialTransformerBlock(
                    d_model=d_model,
                    n_heads=int(cfg["n_heads"]),
                    ffn_mult=float(cfg["ffn_mult"]),
                    dropout=drop,
                    drop_path=dpr[i],
                )
                for i in range(n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)

        self.token_delta_head = nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(drop * 0.5),
            nn.Linear(d_model // 2, 1),
        )
        nn.init.zeros_(self.token_delta_head[-1].weight)
        nn.init.zeros_(self.token_delta_head[-1].bias)
        self.skip_logit_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        att_dim = d_model // 2
        self.mil_V = nn.Linear(d_model, att_dim)
        self.mil_U = nn.Linear(d_model, att_dim)
        self.mil_w = nn.Linear(att_dim, 1)
        self.slide_head = nn.Sequential(
            nn.LayerNorm(d_model + 3),
            nn.Dropout(drop),
            nn.Linear(d_model + 3, 64),
            nn.GELU(),
            nn.Dropout(drop * 0.5),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        grid_embs: torch.Tensor,
        tab_feats: torch.Tensor,
        grid_logits: torch.Tensor,
        grid_fracs: torch.Tensor,
        coords_mm: torch.Tensor,
        pad_mask: torch.Tensor = None,
    ) -> dict:
        grid_logits_col = (
            grid_logits.unsqueeze(-1) if grid_logits.ndim == 2 else grid_logits
        )
        grid_fracs_col = (
            grid_fracs.unsqueeze(-1) if grid_fracs.ndim == 2 else grid_fracs
        )

        grid_probs_col = torch.sigmoid(grid_logits_col)
        raw_in = torch.cat(
            [grid_embs, tab_feats, grid_logits_col, grid_probs_col, grid_fracs_col],
            dim=-1,
        )
        h = self.input_proj(raw_in) + self.pos_enc(coords_mm)
        if pad_mask is not None:
            h = h.masked_fill(pad_mask.unsqueeze(-1), 0.0)

        dist_mm = torch.cdist(coords_mm.float(), coords_mm.float(), p=2)
        log_dist_mm = torch.log1p(dist_mm)

        for blk in self.blocks:
            h = blk(h, log_dist_mm, pad_mask)
        h = self.final_norm(h)
        if pad_mask is not None:
            h = h.masked_fill(pad_mask.unsqueeze(-1), 0.0)

        delta_logit = self.token_delta_head(h).squeeze(-1)
        token_logits = self.skip_logit_scale * grid_logits_col.squeeze(-1) + delta_logit

        att_scores = (
            self.mil_w(torch.tanh(self.mil_V(h)) * torch.sigmoid(self.mil_U(h)))
            .squeeze(-1)
            .float()
        )
        if pad_mask is not None:
            att_scores = att_scores.masked_fill(pad_mask, -1e9)
        att_weights = F.softmax(att_scores, dim=-1).to(h.dtype)
        slide_bag_emb = torch.bmm(att_weights.unsqueeze(1), h).squeeze(1)

        masked_tok_logits = (
            token_logits.float().masked_fill(pad_mask, -1e4)
            if pad_mask is not None
            else token_logits.float()
        )
        max_logit = masked_tok_logits.max(dim=-1).values
        lse_logit = torch.logsumexp(masked_tok_logits, dim=-1) - math.log(
            max(1, token_logits.shape[1])
        )
        top_k = min(5, token_logits.shape[1])
        topk_mean = masked_tok_logits.topk(top_k, dim=-1).values.mean(dim=-1)
        peak_stats = torch.stack([max_logit, lse_logit, topk_mean], dim=-1).to(h.dtype)

        slide_logit = self.slide_head(
            torch.cat([slide_bag_emb, peak_stats], dim=-1)
        ).squeeze(-1)

        return {
            "token_logits": token_logits,
            "slide_logit": slide_logit,
            "mil_attention": att_weights,
            "token_embeddings": h,
        }


class SlideContextLoss(nn.Module):
    """Partial-Annotation-Safe Masked Focal + Slide MIL + FROC Top-K Negative-Slide Suppression."""

    def __init__(self, cfg: dict = None):
        super().__init__()
        cfg = cfg or MODEL_CONFIG["slide_model"]
        self.gamma_pos = float(cfg["token_gamma_pos"])
        self.gamma_neg = float(cfg["token_gamma_neg"])
        self.pos_weight = float(cfg["token_pos_weight"])
        self.w_token_focal = float(cfg["w_token_focal"])
        self.w_slide_mil = float(cfg["w_slide_mil"])
        self.w_neg_topk_fp = float(cfg["w_neg_topk_fp"])
        self.neg_topk_k = int(cfg["neg_topk_k"])
        self.w_spatial_smooth = float(cfg["w_spatial_smooth"])
        self.smooth_radius_mm = float(cfg["smooth_radius_mm"])

    def forward(
        self,
        outputs: dict,
        token_targets: torch.Tensor,
        token_valid_mask: torch.Tensor,
        token_weights: torch.Tensor,
        slide_labels: torch.Tensor,
        coords_mm: torch.Tensor,
        pad_mask: torch.Tensor = None,
    ) -> tuple:
        # Compute loss strictly in float32 for complete AMP numerical & dtype stability
        token_logits = outputs["token_logits"].float()
        slide_logit = outputs["slide_logit"].float()
        zero_anchor = 0.0 * (token_logits.sum() + slide_logit.sum())

        valid_f = token_valid_mask.float()
        if pad_mask is not None:
            valid_f = valid_f * (~pad_mask).float()

        raw_tok_loss = asymmetric_focal_bce_with_logits(
            token_logits,
            token_targets,
            gamma_pos=self.gamma_pos,
            gamma_neg=self.gamma_neg,
            label_smoothing=0.01,
            pos_weight=self.pos_weight,
        )
        eff_w = valid_f * token_weights.float().clamp(min=0.1)
        if eff_w.sum() > 0:
            loss_tok = (raw_tok_loss * eff_w).sum() / eff_w.sum().clamp(min=1.0)
        else:
            loss_tok = zero_anchor

        loss_mil = F.binary_cross_entropy_with_logits(slide_logit, slide_labels.float())

        neg_slide_mask = slide_labels.float() < 0.5
        if neg_slide_mask.any():
            neg_logits = token_logits[neg_slide_mask]
            if pad_mask is not None:
                neg_pad = pad_mask[neg_slide_mask]
                neg_logits_masked = neg_logits.masked_fill(neg_pad, -1e4)
            else:
                neg_logits_masked = neg_logits
            k_eff = min(self.neg_topk_k, neg_logits_masked.shape[1])
            top_neg_logits = neg_logits_masked.topk(k_eff, dim=-1).values
            real_top = (top_neg_logits > -1e3).float()
            neg_targets = torch.zeros_like(top_neg_logits)
            topk_bce = asymmetric_focal_bce_with_logits(
                top_neg_logits, neg_targets, gamma_pos=1.0, gamma_neg=2.0
            )
            loss_neg_topk = (topk_bce * real_top).sum() / real_top.sum().clamp(min=1.0)
        else:
            loss_neg_topk = zero_anchor

        if self.w_spatial_smooth > 0.0 and token_logits.shape[1] > 1:
            probs = torch.sigmoid(token_logits)
            dist = torch.cdist(coords_mm.float(), coords_mm.float(), p=2)
            nbr = (dist > 1e-4) & (dist <= self.smooth_radius_mm)
            if pad_mask is not None:
                not_pad = ~pad_mask
                nbr = nbr & not_pad.unsqueeze(1) & not_pad.unsqueeze(2)
            nbr_f = nbr.float()
            nbr_cnt = nbr_f.sum(dim=-1)
            has_nbr = nbr_cnt > 0
            if has_nbr.any():
                nbr_mean_prob = torch.bmm(nbr_f, probs.unsqueeze(-1)).squeeze(
                    -1
                ) / nbr_cnt.clamp(min=1.0)
                loss_smooth = F.smooth_l1_loss(
                    probs, nbr_mean_prob.detach(), reduction="none"
                )[has_nbr].mean()
            else:
                loss_smooth = zero_anchor
        else:
            loss_smooth = zero_anchor

        total_loss = (
            self.w_token_focal * loss_tok
            + self.w_slide_mil * loss_mil
            + self.w_neg_topk_fp * loss_neg_topk
            + self.w_spatial_smooth * loss_smooth
        )
        metrics = {
            "loss_total": float(total_loss.detach().item()),
            "loss_tok": float(loss_tok.detach().item()),
            "loss_mil": float(loss_mil.detach().item()),
            "loss_neg_topk": float(loss_neg_topk.detach().item()),
        }
        return total_loss, metrics


def build_proposal_lgbm_model(params_override: dict = None) -> lgb.LGBMClassifier:
    """Factory for Stage-3 Regularized LightGBM Region-Level Lesion-Proposal Classifier."""
    params = dict(MODEL_CONFIG["proposal_lgbm"]["params"])
    if params_override:
        params.update(params_override)
    return lgb.LGBMClassifier(**params)


def get_lgbm_fit_callbacks(stopping_rounds: int = None) -> list:
    """Modern LightGBM callbacks with early stopping and silent evaluation logging."""
    sr = int(
        stopping_rounds
        if stopping_rounds is not None
        else MODEL_CONFIG["proposal_lgbm"]["early_stopping_rounds"]
    )
    return [
        lgb.early_stopping(stopping_rounds=sr, first_metric_only=True, verbose=False),
        lgb.log_evaluation(period=0),
    ]


class ProposalProbabilityCalibrator:
    """Logit-space probability blender & temperature calibrator across Stages 1, 2, and 3."""

    def __init__(self):
        self.weights = np.array([0.35, 0.25, 0.40], dtype=np.float64)
        self.temperature = 1.0
        self.bias = 0.0
        self.is_fitted = False

    @staticmethod
    def _safe_logit(p: np.ndarray) -> np.ndarray:
        p_clip = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        return np.log(p_clip / (1.0 - p_clip))

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        z_clip = np.clip(z, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z_clip))

    def fit(
        self,
        p_ctx: np.ndarray,
        p_fine: np.ndarray,
        p_lgbm: np.ndarray,
        y_true: np.ndarray,
        sample_weight: np.ndarray = None,
    ) -> "ProposalProbabilityCalibrator":
        z_mat = np.stack(
            [
                self._safe_logit(p_ctx),
                self._safe_logit(p_fine),
                self._safe_logit(p_lgbm),
            ],
            axis=1,
        )
        y = np.asarray(y_true, dtype=np.float64)
        w = (
            np.ones_like(y)
            if sample_weight is None
            else np.asarray(sample_weight, dtype=np.float64)
        )
        w = w / max(w.mean(), 1e-6)

        def _obj(theta):
            raw_w = theta[:3]
            ew = np.exp(raw_w - raw_w.max())
            ws = ew / ew.sum()
            inv_temp = np.exp(np.clip(theta[3], -2.0, 2.0))
            bias = theta[4]
            z = (z_mat @ ws) * inv_temp + bias
            p = self._sigmoid(z)
            bce = -(y * np.log(p + 1e-9) + (1.0 - y) * np.log(1.0 - p + 1e-9))
            reg = 0.01 * (np.sum(raw_w**2) + theta[3] ** 2 + 0.25 * bias**2)
            return float(np.mean(bce * w) + reg)

        res = minimize(
            _obj,
            x0=np.array([0.0, -0.2, 0.2, 0.0, 0.0], dtype=np.float64),
            method="BFGS",
        )
        if res.success or np.all(np.isfinite(res.x)):
            raw_w = res.x[:3]
            ew = np.exp(raw_w - raw_w.max())
            self.weights = ew / ew.sum()
            self.temperature = float(1.0 / np.exp(np.clip(res.x[3], -2.0, 2.0)))
            self.bias = float(res.x[4])
            self.is_fitted = True
        return self

    def predict_proba(
        self, p_ctx: np.ndarray, p_fine: np.ndarray, p_lgbm: np.ndarray
    ) -> np.ndarray:
        z_mat = np.stack(
            [
                self._safe_logit(p_ctx),
                self._safe_logit(p_fine),
                self._safe_logit(p_lgbm),
            ],
            axis=1,
        )
        z = (z_mat @ self.weights) / max(self.temperature, 1e-3) + self.bias
        probs = self._sigmoid(z)
        return np.clip(np.nan_to_num(probs, nan=0.0), 0.0, 1.0).astype(np.float32)


def _split_decay_params(named_params) -> tuple:
    """Separate weight-decayed parameters from biases, LayerNorm/BatchNorm, and 1D params."""
    decay, no_decay = [], []
    for name, p in named_params:
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
            no_decay.append(p)
        else:
            decay.append(p)
    return decay, no_decay


def build_patch_optimizer_and_scheduler(
    model: MultiScalePatchEncoder,
    total_steps: int,
    cfg: dict = None,
) -> tuple:
    """Differential-LR AdamW (lower LR on pretrained ConvNeXt backbone) + Cosine Warmup."""
    cfg = cfg or MODEL_CONFIG["patch_model"]
    bb_decay, bb_no_decay = _split_decay_params(model.backbone.named_parameters())
    head_named = [
        (n, p) for n, p in model.named_parameters() if not n.startswith("backbone.")
    ]
    hd_decay, hd_no_decay = _split_decay_params(head_named)

    wd = float(cfg["weight_decay"])
    param_groups = [
        {"params": bb_decay, "lr": float(cfg["lr_backbone"]), "weight_decay": wd},
        {"params": bb_no_decay, "lr": float(cfg["lr_backbone"]), "weight_decay": 0.0},
        {"params": hd_decay, "lr": float(cfg["lr_head"]), "weight_decay": wd},
        {"params": hd_no_decay, "lr": float(cfg["lr_head"]), "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)

    total_steps = max(1, int(total_steps))
    warmup_steps = max(1, int(round(total_steps * float(cfg["warmup_ratio"]))))
    min_ratio = float(cfg["min_lr_ratio"])

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        prog = min(max(prog, 0.0), 1.0)
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    return optimizer, scheduler


def build_slide_optimizer_and_scheduler(
    model: SlideContext2DSpatialTransformer,
    total_steps: int,
    cfg: dict = None,
) -> tuple:
    """AdamW + Cosine Annealing with Linear Warmup for Stage-2 Slide Transformer."""
    cfg = cfg or MODEL_CONFIG["slide_model"]
    decay, no_decay = _split_decay_params(model.named_parameters())
    wd = float(cfg["weight_decay"])
    lr = float(cfg["lr"])

    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "lr": lr, "weight_decay": wd},
            {"params": no_decay, "lr": lr, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    total_steps = max(1, int(total_steps))
    warmup_steps = max(1, int(round(total_steps * float(cfg["warmup_ratio"]))))
    min_ratio = float(cfg["min_lr_ratio"])

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        prog = min(max(prog, 0.0), 1.0)
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    return optimizer, scheduler


# ==============================================================================
# 9. Step 3 Training, Token Caching, Proposal Extraction & Official Evaluation
# ==============================================================================
def _make_strat_labels(slides_df: pd.DataFrame, min_count: int = 5) -> np.ndarray:
    """Create balanced slide-level stratification keys guaranteed to have >= min_count per class."""
    min_count = max(2, int(min_count))
    center = slides_df["center_id"].astype(str)
    tumor = slides_df["tumor_type"].astype(str)
    status = slides_df["annotation_status"].astype(str)
    label = slides_df["label"].astype(str)

    lvl1 = center + "_" + tumor + "_" + status
    lvl2 = center + "_" + tumor
    lvl3 = tumor

    # Collapse entire (center_id, tumor_type) group if any annotation_status subgroup is < min_count
    vc1 = lvl1.value_counts()
    rare_lvl2 = set(lvl2[lvl1.map(vc1) < min_count])
    strat = np.where(lvl2.isin(rare_lvl2), lvl2, lvl1)

    # Collapse entire tumor_type group if any (center_id, tumor_type) group is still < min_count
    s_ser = pd.Series(strat, index=slides_df.index)
    vc2 = s_ser.value_counts()
    rare_lvl3 = set(lvl3[s_ser.map(vc2) < min_count])
    strat = np.where(lvl3.isin(rare_lvl3), lvl3, strat)

    # Collapse entire label group if any tumor_type group is still < min_count
    s_ser = pd.Series(strat, index=slides_df.index)
    vc3 = s_ser.value_counts()
    rare_labels = set(label[s_ser.map(vc3) < min_count])
    strat = np.where(label.isin(rare_labels), "label_" + label, strat)

    # Final safety guard: merge any remaining stratum below min_count into the largest compatible stratum
    strat = np.asarray(strat, dtype=object)
    label_arr = label.to_numpy(dtype=object)
    while True:
        vals, counts = np.unique(strat, return_counts=True)
        if len(vals) <= 1 or counts.min() >= min_count:
            break
        smallest_val = vals[int(np.argmin(counts))]
        mask = strat == smallest_val
        lbl = label_arr[mask][0]
        same_lbl_other = [
            (c, v)
            for v, c in zip(vals, counts)
            if v != smallest_val and np.any(label_arr[strat == v] == lbl)
        ]
        if same_lbl_other:
            target_val = max(same_lbl_other, key=lambda t: t[0])[1]
        else:
            other = [(c, v) for v, c in zip(vals, counts) if v != smallest_val]
            target_val = max(other, key=lambda t: t[0])[1]
        strat[mask] = target_val

    return strat.astype(str)


def train_stage1_patch_encoder(
    train_slides_df: pd.DataFrame,
    patches_df: pd.DataFrame,
    model: MultiScalePatchEncoder,
    ema_wrapper: ModelEMA,
    criterion: MultiScalePatchLoss,
) -> tuple:
    """Train Stage-1 MultiScalePatchEncoder strictly on split == 'train' (85/15 slide-disjoint)."""
    t0 = time.time()
    strat_keys = _make_strat_labels(train_slides_df, min_count=3)
    sss = StratifiedShuffleSplit(
        n_splits=1, test_size=TRAIN_CONFIG["s1_val_frac"], random_state=SEED
    )
    tr_slide_idx, va_slide_idx = next(sss.split(train_slides_df, strat_keys))
    s1_tr_slides = set(train_slides_df.iloc[tr_slide_idx]["slide_id"])
    s1_va_slides = set(train_slides_df.iloc[va_slide_idx]["slide_id"])
    assert len(s1_tr_slides.intersection(s1_va_slides)) == 0

    tr_patch_df = patches_df[patches_df["slide_id"].isin(s1_tr_slides)].reset_index(
        drop=True
    )
    va_patch_df = patches_df[patches_df["slide_id"].isin(s1_va_slides)].reset_index(
        drop=True
    )

    tr_ds = MultiScalePatchDataset(tr_patch_df, augment=True)
    va_ds = MultiScalePatchDataset(va_patch_df, augment=False)

    tr_loader = DataLoader(
        tr_ds,
        batch_size=TRAIN_CONFIG["s1_batch_size"],
        shuffle=True,
        num_workers=TRAIN_CONFIG["s1_num_workers"],
        pin_memory=(DEVICE.type == "cuda"),
        drop_last=True,
    )
    va_loader = DataLoader(
        va_ds,
        batch_size=TRAIN_CONFIG["s1_batch_size"] * 2,
        shuffle=False,
        num_workers=TRAIN_CONFIG["s1_num_workers"],
        pin_memory=(DEVICE.type == "cuda"),
        drop_last=False,
    )

    total_steps = len(tr_loader) * TRAIN_CONFIG["s1_epochs"]
    optimizer, scheduler = build_patch_optimizer_and_scheduler(
        model, total_steps=total_steps
    )
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=USE_GRAD_SCALER)

    best_score = -1.0
    best_epoch = 0
    patience_ctr = 0
    ckpt_path = MODEL_CONFIG["checkpoints"]["patch_encoder"]

    print(
        f"[Stage 1] Training MultiScalePatchEncoder | train_slides={len(s1_tr_slides)} "
        f"({len(tr_patch_df)} patches) | internal_val_slides={len(s1_va_slides)} "
        f"({len(va_patch_df)} patches) | amp={AMP_DTYPE}"
    )

    for epoch in range(1, TRAIN_CONFIG["s1_epochs"] + 1):
        ep_t0 = time.time()
        model.train()
        tr_loss_sum = 0.0
        n_batches = 0

        for batch in tr_loader:
            img_g = batch["img_grid"].to(DEVICE, non_blocking=True)
            img_f = batch["img_fine"].to(DEVICE, non_blocking=True)
            feats = batch["features"].to(DEVICE, non_blocking=True)
            y_bin = batch["target_bin"].to(DEVICE, non_blocking=True)
            y_gf = batch["target_grid_frac"].to(DEVICE, non_blocking=True)
            y_ff = batch["target_fine_frac"].to(DEVICE, non_blocking=True)
            w = batch["weight"].to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP
            ):
                out = model(img_g, img_f, feats)
                loss, _ = criterion(out, y_bin, y_gf, y_ff, w)

            if USE_GRAD_SCALER:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), TRAIN_CONFIG["s1_grad_clip"]
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), TRAIN_CONFIG["s1_grad_clip"]
                )
                optimizer.step()

            scheduler.step()
            ema_wrapper.update(model)

            tr_loss_sum += float(loss.detach().item())
            n_batches += 1

        eval_model = ema_wrapper.module
        eval_model.eval()
        va_loss_sum = 0.0
        va_batches = 0
        all_y, all_p_joint, all_p_grid, all_p_fine = [], [], [], []

        with torch.no_grad():
            for batch in va_loader:
                img_g = batch["img_grid"].to(DEVICE, non_blocking=True)
                img_f = batch["img_fine"].to(DEVICE, non_blocking=True)
                feats = batch["features"].to(DEVICE, non_blocking=True)
                y_bin = batch["target_bin"].to(DEVICE, non_blocking=True)
                y_gf = batch["target_grid_frac"].to(DEVICE, non_blocking=True)
                y_ff = batch["target_fine_frac"].to(DEVICE, non_blocking=True)
                w = batch["weight"].to(DEVICE, non_blocking=True)

                with torch.amp.autocast(
                    device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP
                ):
                    out = eval_model(img_g, img_f, feats)
                    vloss, _ = criterion(out, y_bin, y_gf, y_ff, w)

                va_loss_sum += float(vloss.detach().item())
                va_batches += 1
                all_y.append(y_bin.cpu().numpy())
                all_p_joint.append(
                    torch.sigmoid(out["joint_logit"].float()).cpu().numpy()
                )
                all_p_grid.append(
                    torch.sigmoid(out["grid_logit"].float()).cpu().numpy()
                )
                all_p_fine.append(
                    torch.sigmoid(out["fine_logit"].float()).cpu().numpy()
                )

        y_np = np.concatenate(all_y)
        pj_np = np.concatenate(all_p_joint)
        pg_np = np.concatenate(all_p_grid)
        pf_np = np.concatenate(all_p_fine)

        ap_joint = float(average_precision_score(y_np, pj_np))
        ap_grid = float(average_precision_score(y_np, pg_np))
        ap_fine = float(average_precision_score(y_np, pf_np))
        auc_joint = float(roc_auc_score(y_np, pj_np))
        sel_metric = 0.45 * ap_joint + 0.35 * ap_grid + 0.20 * ap_fine
        tr_loss_avg = tr_loss_sum / max(1, n_batches)
        va_loss_avg = va_loss_sum / max(1, va_batches)

        improved = sel_metric > best_score
        if improved:
            best_score = sel_metric
            best_epoch = epoch
            patience_ctr = 0
            torch.save(
                {
                    "epoch": epoch,
                    "sel_metric": best_score,
                    "ap_joint": ap_joint,
                    "ap_grid": ap_grid,
                    "ap_fine": ap_fine,
                    "ema_state_dict": ema_wrapper.module.state_dict(),
                },
                ckpt_path,
            )
        else:
            patience_ctr += 1

        print(
            f"[Stage 1] Ep {epoch:02d}/{TRAIN_CONFIG['s1_epochs']:02d} ({time.time()-ep_t0:.1f}s) | "
            f"tr_loss={tr_loss_avg:.4f} va_loss={va_loss_avg:.4f} | "
            f"AP(joint/grid/fine)={ap_joint:.4f}/{ap_grid:.4f}/{ap_fine:.4f} AUC={auc_joint:.4f}"
            + (" *best*" if improved else "")
        )

        if patience_ctr >= TRAIN_CONFIG["s1_patience"]:
            break

    best_ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    ema_wrapper.module.load_state_dict(best_ckpt["ema_state_dict"])
    ema_wrapper.module.eval()
    model.load_state_dict(best_ckpt["ema_state_dict"])
    model.eval()
    print(
        f"[Stage 1] Finished in {time.time()-t0:.1f}s | best_epoch={best_epoch} | best_AP_blend={best_score:.4f}"
    )

    del tr_loader, va_loader, tr_ds, va_ds, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return ema_wrapper.module, best_ckpt


def _slide_token_cache_path(slide_id: str) -> str:
    return os.path.join(TRAIN_CONFIG["token_cache_dir"], f"{slide_id}.npz")


def _encode_single_slide_tokens_gpu(
    slide_row: dict,
    patches_rgb: list,
    feats_scaled: np.ndarray,
    coords_meta: list,
    encoder_model: MultiScalePatchEncoder,
) -> dict:
    """Run batched GPU encode_grid on a slide's 2.0 um/px tissue grid and return compact arrays."""
    n_tok = len(patches_rgb)
    if n_tok == 0:
        return {
            "grid_embs": np.zeros(
                (0, MODEL_CONFIG["patch_model"]["embed_dim"]), dtype=np.float16
            ),
            "tab_feats": np.zeros((0, len(PATCH_FEATURE_NAMES)), dtype=np.float16),
            "grid_logits": np.zeros((0,), dtype=np.float32),
            "grid_fracs": np.zeros((0,), dtype=np.float32),
            "coords_l0": np.zeros((0, 2), dtype=np.float32),
            "coords_mm": np.zeros((0, 2), dtype=np.float32),
            "grid_ij": np.zeros((0, 2), dtype=np.int32),
            "dist_to_edge_mm": np.zeros((0,), dtype=np.float32),
            "stride_um": np.float32(DATA_CONFIG["grid_stride_um"]),
        }

    bs = TRAIN_CONFIG["token_gpu_batch_size"]
    embs_list, logits_list, fracs_list = [], [], []
    encoder_model.eval()

    with torch.no_grad():
        for i in range(0, n_tok, bs):
            x_img = _patches_rgb_to_tensor(patches_rgb[i : i + bs]).to(
                DEVICE, non_blocking=True
            )
            x_tab = torch.from_numpy(feats_scaled[i : i + bs]).to(
                DEVICE, non_blocking=True
            )
            with torch.amp.autocast(
                device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP
            ):
                out = encoder_model.encode_grid(x_img, x_tab)
            embs_list.append(out["grid_emb"].float().cpu().numpy().astype(np.float16))
            logits_list.append(
                out["grid_logit"].float().cpu().numpy().astype(np.float32)
            )
            fracs_list.append(
                torch.sigmoid(out["grid_frac_logit"].float())
                .cpu()
                .numpy()
                .astype(np.float32)
            )

    coords_l0 = np.array([[m["cx0"], m["cy0"]] for m in coords_meta], dtype=np.float32)
    mpp_x = float(slide_row["mpp_x"])
    mpp_y = float(slide_row["mpp_y"])
    coords_mm = np.stack(
        [coords_l0[:, 0] * mpp_x / 1000.0, coords_l0[:, 1] * mpp_y / 1000.0], axis=1
    ).astype(np.float32)
    coords_mm = coords_mm - coords_mm.mean(axis=0, keepdims=True)

    grid_ij = np.array(
        [[m["grid_iy"], m["grid_ix"]] for m in coords_meta], dtype=np.int32
    )
    dist_edge = np.array([m["dist_to_edge_mm"] for m in coords_meta], dtype=np.float32)
    stride_um = np.float32(coords_meta[0]["stride_um"])

    return {
        "grid_embs": np.concatenate(embs_list, axis=0),
        "tab_feats": feats_scaled.astype(np.float16),
        "grid_logits": np.concatenate(logits_list, axis=0),
        "grid_fracs": np.concatenate(fracs_list, axis=0),
        "coords_l0": coords_l0,
        "coords_mm": coords_mm,
        "grid_ij": grid_ij,
        "dist_to_edge_mm": dist_edge,
        "stride_um": stride_um,
    }


def extract_and_cache_slide_tokens(
    slides_df: pd.DataFrame,
    encoder_model: MultiScalePatchEncoder,
    feature_scaler: RobustScaler,
    split_tag: str,
) -> None:
    """Bounded producer-consumer S3 -> GPU token extractor (identical across splits)."""
    t0 = time.time()
    rows = slides_df.to_dict(orient="records")
    todo = [
        r for r in rows if not os.path.exists(_slide_token_cache_path(r["slide_id"]))
    ]
    if not todo:
        print(f"[TokenCache] {split_tag}: all {len(rows)} slides already cached.")
        return

    max_inflight = TRAIN_CONFIG["token_max_inflight"]
    done_cnt = 0
    total_tokens = 0

    def _fetch_worker(r_dict: dict):
        return extract_slide_grid_patches_and_features(
            r_dict, feature_scaler=feature_scaler, batch_size=128
        )

    with ThreadPoolExecutor(max_workers=TRAIN_CONFIG["token_io_workers"]) as ex:
        inflight = deque()
        idx = 0
        while idx < len(todo) or inflight:
            while idx < len(todo) and len(inflight) < max_inflight:
                r = todo[idx]
                inflight.append((r, ex.submit(_fetch_worker, r)))
                idx += 1

            r, fut = inflight.popleft()
            try:
                patches_rgb, feats_scaled, coords_meta = fut.result()
            except Exception:
                patches_rgb, feats_scaled, coords_meta = _fetch_worker(r)

            tok_dict = _encode_single_slide_tokens_gpu(
                r, patches_rgb, feats_scaled, coords_meta, encoder_model
            )
            np.savez(_slide_token_cache_path(r["slide_id"]), **tok_dict)
            total_tokens += len(coords_meta)
            done_cnt += 1
            del patches_rgb, feats_scaled, coords_meta, tok_dict

    print(
        f"[TokenCache] {split_tag}: extracted {done_cnt}/{len(rows)} slides "
        f"({total_tokens} tokens) in {time.time()-t0:.1f}s"
    )


def load_slide_tokens(slide_id: str) -> dict:
    """Load cached Stage-1 token arrays for a slide."""
    with np.load(_slide_token_cache_path(slide_id)) as d:
        return {
            "grid_embs": d["grid_embs"].astype(np.float32),
            "tab_feats": d["tab_feats"].astype(np.float32),
            "grid_logits": d["grid_logits"].astype(np.float32),
            "grid_fracs": d["grid_fracs"].astype(np.float32),
            "coords_l0": d["coords_l0"].astype(np.float32),
            "coords_mm": d["coords_mm"].astype(np.float32),
            "grid_ij": d["grid_ij"].astype(np.int32),
            "dist_to_edge_mm": d["dist_to_edge_mm"].astype(np.float32),
            "stride_um": float(d["stride_um"]),
        }


def build_train_slide_token_supervision(train_df: pd.DataFrame) -> dict:
    """Build partial-annotation-safe token targets, valid masks, and lesion weights on train only."""
    t0 = time.time()
    grid_fov_um = float(DATA_CONFIG["patch_size"]) * float(
        DATA_CONFIG["grid_target_mpp"]
    )
    sup_dict = {}

    for row in train_df.to_dict(orient="records"):
        assert (
            row["split"] == "train"
        ), "Supervision builder restricted to split=='train'"
        sid = row["slide_id"]
        tok = load_slide_tokens(sid)
        n_tok = len(tok["grid_logits"])
        label = int(row["label"])
        anno_status = str(row["annotation_status"])

        targets = np.zeros(n_tok, dtype=np.float32)
        valid_mask = np.ones(n_tok, dtype=bool)
        weights = np.ones(n_tok, dtype=np.float32)

        if label == 1 and n_tok > 0:
            anno_path = os.path.join(TRAIN_ANNO_DIR, f"{sid}.pkl")
            if os.path.exists(anno_path):
                with open(anno_path, "rb") as af:
                    anno_obj = pickle.load(af)
                xml_data = anno_obj["xml_data"]
                lesions = anno_obj["lesions"]
                mpp_x = float(row["mpp_x"])
                mpp_y = float(row["mpp_y"])
                coords_l0 = tok["coords_l0"]

                les_boxes = [
                    (
                        l["bbox_l0"],
                        l["lesion_class"],
                        l["centroid_x0"],
                        l["centroid_y0"],
                    )
                    for l in lesions
                ]

                for i in range(n_tok):
                    cx0, cy0 = float(coords_l0[i, 0]), float(coords_l0[i, 1])
                    g_frac, g_ctr = evaluate_patch_tumor_label(
                        cx0, cy0, grid_fov_um, mpp_x, mpp_y, xml_data, raster_res=48
                    )
                    if g_ctr == 1 or g_frac >= 0.15:
                        targets[i] = 1.0
                        valid_mask[i] = True
                        l_cls = "macro"
                        best_d2 = float("inf")
                        for bb, cls_name, lcx, lcy in les_boxes:
                            pad = 300.0 / mpp_x
                            if (
                                bb[0] - pad <= cx0 <= bb[2] + pad
                                and bb[1] - pad <= cy0 <= bb[3] + pad
                            ):
                                d2 = (cx0 - lcx) ** 2 + (cy0 - lcy) ** 2
                                if d2 < best_d2:
                                    best_d2 = d2
                                    l_cls = cls_name
                        if l_cls == "micro":
                            weights[i] = 2.5
                        elif l_cls == "itc":
                            weights[i] = 0.4
                        else:
                            weights[i] = 1.0
                    elif g_frac > 0.0:
                        valid_mask[i] = False
                    else:
                        if anno_status == "partial":
                            valid_mask[i] = False
                        else:
                            targets[i] = 0.0
                            valid_mask[i] = True
                            weights[i] = 1.0
            else:
                valid_mask[:] = False

        sup_dict[sid] = {
            "slide_label": float(label),
            "annotation_status": anno_status,
            "targets": targets,
            "valid_mask": valid_mask,
            "weights": weights,
        }

    total_pos = sum(int((v["targets"] > 0.5).sum()) for v in sup_dict.values())
    total_masked = sum(int((~v["valid_mask"]).sum()) for v in sup_dict.values())
    print(
        f"[Stage 2] Built partial-safe token supervision for {len(sup_dict)} train slides in "
        f"{time.time()-t0:.1f}s | pos_tokens={total_pos} | masked_unmarked_or_rim={total_masked}"
    )
    return sup_dict


def _collate_slide_batch(
    slide_ids: list,
    token_store: dict,
    sup_store: dict,
    augment: bool = False,
) -> dict:
    """Collate variable-length slide token bags with optional 2D isometric & token regularization."""
    batch_items = []
    for sid in slide_ids:
        tok = token_store[sid]
        sup = sup_store[sid]
        n = len(tok["grid_logits"])
        if n == 0:
            continue

        embs = tok["grid_embs"].copy()
        tabs = tok["tab_feats"].copy()
        glog = tok["grid_logits"].copy()
        gfrac = tok["grid_fracs"].copy()
        xy = tok["coords_mm"].copy()
        tgt = sup["targets"].copy()
        vmask = sup["valid_mask"].copy()
        w = sup["weights"].copy()

        if augment and n > 16:
            theta = np.random.uniform(0.0, 2.0 * math.pi)
            c, s = math.cos(theta), math.sin(theta)
            rot = np.array([[c, -s], [s, c]], dtype=np.float32)
            xy = xy @ rot.T
            if np.random.rand() < 0.5:
                xy[:, 0] = -xy[:, 0]
            if np.random.rand() < 0.5:
                xy[:, 1] = -xy[:, 1]

            drop_p = TRAIN_CONFIG["s2_token_drop_prob"]
            keep = (np.random.rand(n) >= drop_p) | (tgt > 0.5)
            if keep.sum() >= 8:
                embs = embs[keep]
                tabs = tabs[keep]
                glog = glog[keep]
                gfrac = gfrac[keep]
                xy = xy[keep]
                tgt = tgt[keep]
                vmask = vmask[keep]
                w = w[keep]

            embs += np.random.normal(
                0.0, TRAIN_CONFIG["s2_emb_noise_std"], size=embs.shape
            ).astype(np.float32)
            glog += np.random.normal(
                0.0, TRAIN_CONFIG["s2_logit_noise_std"], size=glog.shape
            ).astype(np.float32)

        batch_items.append(
            (embs, tabs, glog, gfrac, xy, tgt, vmask, w, sup["slide_label"])
        )

    B = len(batch_items)
    max_n = max(x[0].shape[0] for x in batch_items)
    d_emb = batch_items[0][0].shape[1]
    d_tab = batch_items[0][1].shape[1]

    b_embs = np.zeros((B, max_n, d_emb), dtype=np.float32)
    b_tabs = np.zeros((B, max_n, d_tab), dtype=np.float32)
    b_glog = np.zeros((B, max_n), dtype=np.float32)
    b_gfrac = np.zeros((B, max_n), dtype=np.float32)
    b_xy = np.zeros((B, max_n, 2), dtype=np.float32)
    b_tgt = np.zeros((B, max_n), dtype=np.float32)
    b_vmask = np.zeros((B, max_n), dtype=bool)
    b_w = np.ones((B, max_n), dtype=np.float32)
    b_pad = np.ones((B, max_n), dtype=bool)
    b_slabel = np.zeros((B,), dtype=np.float32)

    for i, (embs, tabs, glog, gfrac, xy, tgt, vmask, w, slab) in enumerate(batch_items):
        m = len(glog)
        b_embs[i, :m] = embs
        b_tabs[i, :m] = tabs
        b_glog[i, :m] = glog
        b_gfrac[i, :m] = gfrac
        b_xy[i, :m] = xy
        b_tgt[i, :m] = tgt
        b_vmask[i, :m] = vmask
        b_w[i, :m] = w
        b_pad[i, :m] = False
        b_slabel[i] = slab

    return {
        "grid_embs": torch.from_numpy(b_embs).to(DEVICE),
        "tab_feats": torch.from_numpy(b_tabs).to(DEVICE),
        "grid_logits": torch.from_numpy(b_glog).to(DEVICE),
        "grid_fracs": torch.from_numpy(b_gfrac).to(DEVICE),
        "coords_mm": torch.from_numpy(b_xy).to(DEVICE),
        "token_targets": torch.from_numpy(b_tgt).to(DEVICE),
        "token_valid_mask": torch.from_numpy(b_vmask).to(DEVICE),
        "token_weights": torch.from_numpy(b_w).to(DEVICE),
        "pad_mask": torch.from_numpy(b_pad).to(DEVICE),
        "slide_labels": torch.from_numpy(b_slabel).to(DEVICE),
    }


@torch.no_grad()
def predict_slide_stage2_ensemble(tok: dict, fold_models: list) -> dict:
    """Run Stage-2 SlideContext2DSpatialTransformer ensemble on a single slide's token bag."""
    n = len(tok["grid_logits"])
    if n == 0:
        return {
            "ctx_logits": np.zeros((0,), dtype=np.float32),
            "ctx_probs": np.zeros((0,), dtype=np.float32),
            "slide_mil_prob": 0.0,
        }

    g_emb = torch.from_numpy(tok["grid_embs"]).unsqueeze(0).to(DEVICE)
    t_feat = torch.from_numpy(tok["tab_feats"]).unsqueeze(0).to(DEVICE)
    g_log = torch.from_numpy(tok["grid_logits"]).unsqueeze(0).to(DEVICE)
    g_frac = torch.from_numpy(tok["grid_fracs"]).unsqueeze(0).to(DEVICE)
    xy_mm = torch.from_numpy(tok["coords_mm"]).unsqueeze(0).to(DEVICE)
    pad_m = torch.zeros((1, n), dtype=torch.bool, device=DEVICE)

    tok_logits_sum = np.zeros((n,), dtype=np.float64)
    slide_logit_sum = 0.0

    for mdl in fold_models:
        mdl.eval()
        with torch.amp.autocast(
            device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP
        ):
            out = mdl(g_emb, t_feat, g_log, g_frac, xy_mm, pad_m)
        tok_logits_sum += out["token_logits"][0].float().cpu().numpy()
        slide_logit_sum += float(out["slide_logit"][0].float().cpu().item())

    avg_tok_logits = (tok_logits_sum / len(fold_models)).astype(np.float32)
    avg_slide_logit = slide_logit_sum / len(fold_models)
    ctx_probs = (1.0 / (1.0 + np.exp(-np.clip(avg_tok_logits, -30.0, 30.0)))).astype(
        np.float32
    )
    slide_mil_prob = float(
        1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, avg_slide_logit))))
    )
    return {
        "ctx_logits": avg_tok_logits,
        "ctx_probs": ctx_probs,
        "slide_mil_prob": slide_mil_prob,
    }


def train_stage2_slide_transformer_cv(
    train_df: pd.DataFrame,
    base_model: SlideContext2DSpatialTransformer,
    criterion: SlideContextLoss,
) -> tuple:
    """Train 5-fold slide-disjoint SlideContext2DSpatialTransformer strictly on split == 'train'."""
    t0 = time.time()
    sup_store = build_train_slide_token_supervision(train_df)
    token_store = {sid: load_slide_tokens(sid) for sid in train_df["slide_id"].tolist()}

    n_folds = TRAIN_CONFIG["n_cv_folds"]
    strat_keys = _make_strat_labels(train_df, min_count=n_folds)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)

    slide_to_fold = {}
    fold_models = []
    fold_state_dicts = []
    oof_stage2 = {}

    base_init_sd = copy.deepcopy(base_model.state_dict())
    bs = TRAIN_CONFIG["s2_batch_size"]
    grad_accum = TRAIN_CONFIG["s2_grad_accum"]

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(train_df, strat_keys)):
        tr_sids = train_df.iloc[tr_idx]["slide_id"].tolist()
        va_sids = train_df.iloc[va_idx]["slide_id"].tolist()
        for sid in va_sids:
            slide_to_fold[sid] = fold_idx

        seed_everything(SEED + 100 * fold_idx)
        if fold_idx == 0:
            mdl = base_model
            mdl.load_state_dict(base_init_sd)
        else:
            mdl = SlideContext2DSpatialTransformer(MODEL_CONFIG["slide_model"]).to(
                DEVICE
            )

        steps_per_epoch = max(1, math.ceil(len(tr_sids) / (bs * grad_accum)))
        optimizer, scheduler = build_slide_optimizer_and_scheduler(
            mdl, total_steps=steps_per_epoch * TRAIN_CONFIG["s2_epochs"]
        )
        scaler = torch.amp.GradScaler(DEVICE.type, enabled=USE_GRAD_SCALER)

        best_val_score = -1.0
        best_sd = None
        best_metrics = (0.0, 0.5, 0.0)
        patience_ctr = 0
        rng = np.random.default_rng(SEED + fold_idx)

        for epoch in range(1, TRAIN_CONFIG["s2_epochs"] + 1):
            mdl.train()
            shuffled = list(tr_sids)
            rng.shuffle(shuffled)
            optimizer.zero_grad(set_to_none=True)
            n_micro = 0

            for b_start in range(0, len(shuffled), bs):
                b_sids = shuffled[b_start : b_start + bs]
                batch = _collate_slide_batch(
                    b_sids, token_store, sup_store, augment=True
                )
                with torch.amp.autocast(
                    device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP
                ):
                    out = mdl(
                        batch["grid_embs"],
                        batch["tab_feats"],
                        batch["grid_logits"],
                        batch["grid_fracs"],
                        batch["coords_mm"],
                        batch["pad_mask"],
                    )
                    loss, _ = criterion(
                        out,
                        batch["token_targets"],
                        batch["token_valid_mask"],
                        batch["token_weights"],
                        batch["slide_labels"],
                        batch["coords_mm"],
                        batch["pad_mask"],
                    )
                    loss_scaled = loss / float(grad_accum)

                if USE_GRAD_SCALER:
                    scaler.scale(loss_scaled).backward()
                else:
                    loss_scaled.backward()

                n_micro += 1
                is_step = (n_micro % grad_accum == 0) or (b_start + bs >= len(shuffled))
                if is_step:
                    if USE_GRAD_SCALER:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            mdl.parameters(), TRAIN_CONFIG["s2_grad_clip"]
                        )
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(
                            mdl.parameters(), TRAIN_CONFIG["s2_grad_clip"]
                        )
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()

            mdl.eval()
            va_tok_y, va_tok_p = [], []
            va_sl_y, va_sl_p = [], []
            neg_peak_means = []

            for sid in va_sids:
                pred = predict_slide_stage2_ensemble(token_store[sid], [mdl])
                sup = sup_store[sid]
                vm = sup["valid_mask"]
                if vm.any():
                    va_tok_y.append(sup["targets"][vm])
                    va_tok_p.append(pred["ctx_probs"][vm])
                va_sl_y.append(sup["slide_label"])
                va_sl_p.append(pred["slide_mil_prob"])
                if sup["slide_label"] < 0.5 and len(pred["ctx_probs"]) > 0:
                    topk = np.sort(pred["ctx_probs"])[-min(4, len(pred["ctx_probs"])) :]
                    neg_peak_means.append(float(topk.mean()))

            tok_y_all = np.concatenate(va_tok_y)
            tok_p_all = np.concatenate(va_tok_p)
            tok_ap = (
                float(average_precision_score(tok_y_all, tok_p_all))
                if (tok_y_all.sum() > 0)
                else 0.0
            )
            slide_auc = (
                float(roc_auc_score(va_sl_y, va_sl_p))
                if (len(set(va_sl_y)) > 1)
                else 0.5
            )
            neg_fp_pen = float(np.mean(neg_peak_means)) if neg_peak_means else 0.0
            val_score = 0.65 * tok_ap + 0.35 * slide_auc - 0.15 * neg_fp_pen

            if val_score > best_val_score:
                best_val_score = val_score
                best_sd = copy.deepcopy(mdl.state_dict())
                best_metrics = (tok_ap, slide_auc, neg_fp_pen)
                patience_ctr = 0
            else:
                patience_ctr += 1

            if patience_ctr >= TRAIN_CONFIG["s2_patience"]:
                break

        mdl.load_state_dict(best_sd)
        mdl.eval()
        fold_models.append(mdl)
        fold_state_dicts.append({k: v.cpu() for k, v in best_sd.items()})

        for sid in va_sids:
            oof_stage2[sid] = predict_slide_stage2_ensemble(token_store[sid], [mdl])

        print(
            f"[Stage 2] Fold {fold_idx+1}/{n_folds} done | best_composite={best_val_score:.4f} "
            f"| tok_AP={best_metrics[0]:.4f} | slide_AUC={best_metrics[1]:.4f} | neg_top4_prob={best_metrics[2]:.4f}"
        )

    oof_y_tok, oof_p_s1, oof_p_s2 = [], [], []
    oof_y_sl, oof_p_sl = [], []
    for sid in train_df["slide_id"].tolist():
        sup = sup_store[sid]
        tok = token_store[sid]
        vm = sup["valid_mask"]
        if vm.any():
            oof_y_tok.append(sup["targets"][vm])
            oof_p_s1.append(
                1.0 / (1.0 + np.exp(-np.clip(tok["grid_logits"][vm], -30.0, 30.0)))
            )
            oof_p_s2.append(oof_stage2[sid]["ctx_probs"][vm])
        oof_y_sl.append(sup["slide_label"])
        oof_p_sl.append(oof_stage2[sid]["slide_mil_prob"])

    ap_s1 = float(
        average_precision_score(np.concatenate(oof_y_tok), np.concatenate(oof_p_s1))
    )
    ap_s2 = float(
        average_precision_score(np.concatenate(oof_y_tok), np.concatenate(oof_p_s2))
    )
    auc_sl = float(roc_auc_score(oof_y_sl, oof_p_sl))

    torch.save(
        {
            "n_folds": n_folds,
            "fold_state_dicts": fold_state_dicts,
            "oof_tok_ap_s1": ap_s1,
            "oof_tok_ap_s2": ap_s2,
            "oof_slide_auc": auc_sl,
        },
        MODEL_CONFIG["checkpoints"]["slide_transformer"],
    )
    print(
        f"[Stage 2] 5-Fold CV complete in {time.time()-t0:.1f}s | "
        f"OOF Token PR-AUC: Stage-1={ap_s1:.4f} -> Stage-2={ap_s2:.4f} | OOF Slide AUROC={auc_sl:.4f}"
    )

    del token_store
    gc.collect()
    return fold_models, slide_to_fold, oof_stage2


def extract_slide_candidate_proposals(
    slide_row: dict,
    tok: dict,
    s2_pred: dict,
) -> list:
    """Extract candidate lesion proposals from Stage-2 contextual map (identical across splits)."""
    n_tok = len(tok["grid_logits"])
    if n_tok == 0:
        return []

    ctx_probs = s2_pred["ctx_probs"]
    ctx_logits = s2_pred["ctx_logits"]
    slide_mil_prob = float(s2_pred["slide_mil_prob"])
    grid_probs = (
        1.0 / (1.0 + np.exp(-np.clip(tok["grid_logits"], -30.0, 30.0)))
    ).astype(np.float32)
    grid_fracs = tok["grid_fracs"]
    coords_l0 = tok["coords_l0"]
    coords_mm = tok["coords_mm"]
    grid_ij = tok["grid_ij"]
    dist_edge = tok["dist_to_edge_mm"]
    stride_um = float(tok["stride_um"])
    mpp_x = float(slide_row["mpp_x"])
    mpp_y = float(slide_row["mpp_y"])

    slide_ctx_max = float(ctx_probs.max())
    slide_ctx_q99 = float(np.percentile(ctx_probs, 99.0))
    slide_ctx_q95 = float(np.percentile(ctx_probs, 95.0))
    slide_num_tokens_log = float(math.log1p(n_tok))

    iy_min, ix_min = int(grid_ij[:, 0].min()), int(grid_ij[:, 1].min())
    rel_iy = grid_ij[:, 0] - iy_min
    rel_ix = grid_ij[:, 1] - ix_min
    gh = int(rel_iy.max()) + 1
    gw = int(rel_ix.max()) + 1

    prob_map = np.zeros((gh, gw), dtype=np.float32)
    tok_idx_map = np.full((gh, gw), -1, dtype=np.int32)
    prob_map[rel_iy, rel_ix] = ctx_probs
    tok_idx_map[rel_iy, rel_ix] = np.arange(n_tok, dtype=np.int32)

    dilated_3x3 = cv2.dilate(prob_map, np.ones((3, 3), dtype=np.uint8))
    is_local_max = (prob_map >= dilated_3x3 - 1e-7) & (tok_idx_map >= 0)

    raw_proposals = []

    cc_bin = (prob_map >= TRAIN_CONFIG["prop_cc_thresh"]).astype(np.uint8)
    num_cc, cc_labels = cv2.connectedComponents(cc_bin, connectivity=8)

    for cc_id in range(1, num_cc):
        ys, xs = np.where(cc_labels == cc_id)
        cc_tok_indices = tok_idx_map[ys, xs]
        cc_tok_indices = cc_tok_indices[cc_tok_indices >= 0]
        if len(cc_tok_indices) == 0:
            continue

        cc_probs = ctx_probs[cc_tok_indices]
        order = np.argsort(-cc_probs)
        primary_tok = int(cc_tok_indices[order[0]])

        sub_peaks = [primary_tok]
        if len(cc_tok_indices) >= 6:
            for k_ord in order[1:]:
                t_idx = int(cc_tok_indices[k_ord])
                if ctx_probs[t_idx] < TRAIN_CONFIG["prop_subpeak_thresh"]:
                    break
                ry, rx = int(rel_iy[t_idx]), int(rel_ix[t_idx])
                if not is_local_max[ry, rx]:
                    continue
                too_close = False
                for sp in sub_peaks:
                    d_um = float(
                        math.hypot(
                            (coords_l0[t_idx, 0] - coords_l0[sp, 0]) * mpp_x,
                            (coords_l0[t_idx, 1] - coords_l0[sp, 1]) * mpp_y,
                        )
                    )
                    if d_um < TRAIN_CONFIG["prop_subpeak_sep_um"]:
                        too_close = True
                        break
                if not too_close:
                    sub_peaks.append(t_idx)
                    if len(sub_peaks) >= 4:
                        break

        if len(sub_peaks) == 1:
            groups = [(primary_tok, cc_tok_indices)]
        else:
            sp_xy = coords_mm[sub_peaks]
            cc_xy = coords_mm[cc_tok_indices]
            d2 = np.sum((cc_xy[:, None, :] - sp_xy[None, :, :]) ** 2, axis=-1)
            assign = np.argmin(d2, axis=1)
            groups = []
            for g_i, sp_tok in enumerate(sub_peaks):
                mem = cc_tok_indices[assign == g_i]
                if len(mem) == 0:
                    mem = np.array([sp_tok], dtype=np.int32)
                groups.append((sp_tok, mem))

        for peak_tok, mem_idx in groups:
            raw_proposals.append((peak_tok, mem_idx))

    lm_ys, lm_xs = np.where(
        is_local_max & (prob_map >= TRAIN_CONFIG["prop_peak_min_thresh"])
    )
    for ry, rx in zip(lm_ys, lm_xs):
        t_idx = int(tok_idx_map[ry, rx])
        if cc_bin[ry, rx] > 0:
            continue
        y0, y1 = max(0, ry - 1), min(gh, ry + 2)
        x0, x1 = max(0, rx - 1), min(gw, rx + 2)
        sub_ids = tok_idx_map[y0:y1, x0:x1].ravel()
        sub_ids = sub_ids[sub_ids >= 0]
        thr_loc = 0.4 * ctx_probs[t_idx]
        mem_idx = sub_ids[ctx_probs[sub_ids] >= thr_loc]
        if len(mem_idx) == 0:
            mem_idx = np.array([t_idx], dtype=np.int32)
        raw_proposals.append((t_idx, mem_idx))

    if not raw_proposals:
        top_t = int(np.argmax(ctx_probs))
        if ctx_probs[top_t] >= TRAIN_CONFIG["min_det_confidence"]:
            raw_proposals.append((top_t, np.array([top_t], dtype=np.int32)))
        else:
            return []

    raw_proposals.sort(key=lambda item: float(ctx_probs[item[0]]), reverse=True)
    kept = []
    for peak_tok, mem_idx in raw_proposals:
        px0, py0 = float(coords_l0[peak_tok, 0]), float(coords_l0[peak_tok, 1])
        suppress = False
        for prev in kept:
            d_um = math.hypot(
                (px0 - prev["peak_cx0"]) * mpp_x, (py0 - prev["peak_cy0"]) * mpp_y
            )
            if d_um < TRAIN_CONFIG["prop_nms_dist_um"]:
                suppress = True
                break
        if suppress:
            continue

        mem_xy0 = coords_l0[mem_idx]
        d_from_peak = np.hypot(
            (mem_xy0[:, 0] - px0) * mpp_x, (mem_xy0[:, 1] - py0) * mpp_y
        )
        near_mask = d_from_peak <= (1.55 * stride_um)
        near_idx = mem_idx[near_mask] if near_mask.any() else np.array([peak_tok])
        w_loc = np.power(np.clip(ctx_probs[near_idx], 1e-4, 1.0), 3.0)
        det_cx0 = float(np.sum(coords_l0[near_idx, 0] * w_loc) / np.sum(w_loc))
        det_cy0 = float(np.sum(coords_l0[near_idx, 1] * w_loc) / np.sum(w_loc))

        n_mem = int(len(mem_idx))
        area_mm2 = float(n_mem * ((stride_um / 1000.0) ** 2))
        equiv_diam_um = float(2.0 * math.sqrt(max(area_mm2 * 1e6, 1.0) / math.pi))
        if n_mem >= 3:
            pts_um = (coords_mm[mem_idx] * 1000.0).astype(np.float32)
            rect = cv2.minAreaRect(pts_um)
            s1, s2 = float(rect[1][0]) + stride_um, float(rect[1][1]) + stride_um
            major_um = max(s1, s2)
            minor_um = max(min(s1, s2), stride_um * 0.5)
        elif n_mem == 2:
            d_pair = float(
                math.hypot(
                    (coords_mm[mem_idx[0], 0] - coords_mm[mem_idx[1], 0]) * 1000.0,
                    (coords_mm[mem_idx[0], 1] - coords_mm[mem_idx[1], 1]) * 1000.0,
                )
            )
            major_um = d_pair + stride_um
            minor_um = stride_um
        else:
            major_um = stride_um
            minor_um = stride_um
        aspect_ratio = float(np.clip(major_um / max(minor_um, 1.0), 1.0, 20.0))

        c_p = ctx_probs[mem_idx]
        c_l = ctx_logits[mem_idx]
        g_p = grid_probs[mem_idx]
        g_f = grid_fracs[mem_idx]
        c_peak = float(ctx_probs[peak_tok])
        c_mean = float(c_p.mean())

        mem_order = np.argsort(-c_p)
        verify_toks = [int(mem_idx[mem_order[0]])]
        if len(mem_order) >= 2:
            t2 = int(mem_idx[mem_order[1]])
            if ctx_probs[t2] >= 0.45 * c_peak:
                verify_toks.append(t2)

        kept.append(
            {
                "slide_id": slide_row["slide_id"],
                "peak_tok": int(peak_tok),
                "verify_toks": verify_toks,
                "peak_cx0": px0,
                "peak_cy0": py0,
                "det_cx0": det_cx0,
                "det_cy0": det_cy0,
                "base_feats": {
                    "ctx_prob_peak": c_peak,
                    "ctx_prob_q90": float(np.percentile(c_p, 90.0)),
                    "ctx_prob_mean": c_mean,
                    "ctx_logit_peak": float(ctx_logits[peak_tok]),
                    "ctx_logit_mean": float(c_l.mean()),
                    "grid_prob_peak": float(grid_probs[peak_tok]),
                    "grid_prob_mean": float(g_p.mean()),
                    "grid_frac_peak": float(grid_fracs[peak_tok]),
                    "grid_frac_mean": float(g_f.mean()),
                    "slide_mil_prob": slide_mil_prob,
                    "slide_ctx_max": slide_ctx_max,
                    "slide_ctx_q99": slide_ctx_q99,
                    "slide_ctx_q95": slide_ctx_q95,
                    "slide_num_tokens_log": slide_num_tokens_log,
                    "peak_to_slide_max_ratio": float(c_peak / max(slide_ctx_max, 1e-6)),
                    "peak_minus_slide_q99": float(c_peak - slide_ctx_q99),
                    "proposal_rank_in_slide": float(len(kept)),
                    "num_tokens_in_cc": float(n_mem),
                    "area_mm2": area_mm2,
                    "equiv_diam_um": equiv_diam_um,
                    "major_axis_um": float(major_um),
                    "minor_axis_um": float(minor_um),
                    "aspect_ratio": aspect_ratio,
                    "prob_mass_sum": float(c_p.sum()),
                    "peak_sharpness_ratio": float(c_peak / max(c_mean, 1e-6)),
                    "dist_to_edge_mm_min": float(dist_edge[mem_idx].min()),
                    "H_mean_rel_peak": float(
                        tok["tab_feats"][peak_tok, H_REL_FEAT_IDX]
                    ),
                },
            }
        )
        if len(kept) >= TRAIN_CONFIG["max_proposals_per_slide"]:
            break

    return kept


@torch.no_grad()
def _score_fine_crops_gpu_with_tta(
    fine_imgs_rgb: list,
    grid_embs_np: np.ndarray,
    tab_feats_np: np.ndarray,
    encoder_model: MultiScalePatchEncoder,
    tta_views: int = 4,
) -> tuple:
    """Score targeted 1.0 um/px cellular crops with 4-view D4 symmetry TTA."""
    m = len(fine_imgs_rgb)
    if m == 0:
        empty = np.zeros((0,), dtype=np.float32)
        return empty, empty, empty

    encoder_model.eval()
    base_img = _patches_rgb_to_tensor(fine_imgs_rgb).to(DEVICE, non_blocking=True)
    g_emb_t = torch.from_numpy(grid_embs_np.astype(np.float32)).to(
        DEVICE, non_blocking=True
    )
    tab_t = torch.from_numpy(tab_feats_np.astype(np.float32)).to(
        DEVICE, non_blocking=True
    )

    views = [base_img]
    if tta_views >= 2:
        views.append(torch.flip(base_img, dims=[3]))
    if tta_views >= 3:
        views.append(torch.rot90(base_img, k=1, dims=[2, 3]))
    if tta_views >= 4:
        views.append(torch.flip(base_img, dims=[2]))

    fine_prob_acc = np.zeros((m,), dtype=np.float64)
    joint_prob_acc = np.zeros((m,), dtype=np.float64)
    fine_frac_acc = np.zeros((m,), dtype=np.float64)

    with torch.amp.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
        tab_g = encoder_model.grid_film.encoder(tab_t)
        for v_img in views:
            f_out = encoder_model.encode_fine(v_img, tab_t)
            tab_comb = 0.5 * (tab_g + f_out["fine_tab_emb"])
            j_out = encoder_model.fuse_multiscale(g_emb_t, f_out["fine_emb"], tab_comb)

            fine_prob_acc += torch.sigmoid(f_out["fine_logit"].float()).cpu().numpy()
            joint_prob_acc += torch.sigmoid(j_out["joint_logit"].float()).cpu().numpy()
            fine_frac_acc += (
                torch.sigmoid(f_out["fine_frac_logit"].float()).cpu().numpy()
            )

    nv = float(len(views))
    return (
        (fine_prob_acc / nv).astype(np.float32),
        (joint_prob_acc / nv).astype(np.float32),
        (fine_frac_acc / nv).astype(np.float32),
    )


def enrich_slides_proposals_with_fine_crops(
    slides_rows: list,
    proposals_by_slide: dict,
    tokens_by_slide: dict,
    encoder_model: MultiScalePatchEncoder,
) -> dict:
    """Parallel S3 prefetch of 1.0 um/px crops + 4-view TTA scoring + 36-feature assembly."""
    active_slides = [
        r for r in slides_rows if len(proposals_by_slide.get(r["slide_id"], [])) > 0
    ]

    def _fetch_slide_fine(r_dict: dict):
        sid = r_dict["slide_id"]
        props = proposals_by_slide[sid]
        tok = tokens_by_slide[sid]
        coords_l0 = tok["coords_l0"]
        uniq_toks = []
        seen = set()
        for p in props:
            for ti in p["verify_toks"]:
                if ti not in seen:
                    seen.add(ti)
                    uniq_toks.append(ti)
        centers = [
            (float(coords_l0[ti, 0]), float(coords_l0[ti, 1])) for ti in uniq_toks
        ]
        imgs = extract_fine_crops_for_coords(
            r_dict,
            centers,
            target_mpp=DATA_CONFIG["fine_target_mpp"],
            patch_size=DATA_CONFIG["patch_size"],
        )
        return sid, uniq_toks, imgs

    enriched = {r["slide_id"]: [] for r in slides_rows}
    if not active_slides:
        return enriched

    with ThreadPoolExecutor(max_workers=TRAIN_CONFIG["fine_io_workers"]) as ex:
        inflight = deque()
        idx = 0
        max_in = TRAIN_CONFIG["fine_io_workers"] * 2
        while idx < len(active_slides) or inflight:
            while idx < len(active_slides) and len(inflight) < max_in:
                r = active_slides[idx]
                inflight.append((r, ex.submit(_fetch_slide_fine, r)))
                idx += 1

            r, fut = inflight.popleft()
            try:
                sid, uniq_toks, imgs = fut.result()
            except Exception:
                sid, uniq_toks, imgs = _fetch_slide_fine(r)

            tok = tokens_by_slide[sid]
            u_idx = np.array(uniq_toks, dtype=np.int32)
            f_probs, j_probs, f_fracs = _score_fine_crops_gpu_with_tta(
                imgs,
                tok["grid_embs"][u_idx],
                tok["tab_feats"][u_idx],
                encoder_model,
                tta_views=TRAIN_CONFIG["fine_tta_views"],
            )
            tok_score_map = {
                int(ti): (float(fp), float(jp), float(ff))
                for ti, fp, jp, ff in zip(uniq_toks, f_probs, j_probs, f_fracs)
            }

            slide_out = []
            for p in proposals_by_slide[sid]:
                pk = p["peak_tok"]
                fp_pk, jp_pk, ff_pk = tok_score_map[pk]
                vt_scores = [tok_score_map[ti] for ti in p["verify_toks"]]
                fp_mean = float(np.mean([s[0] for s in vt_scores]))
                jp_mean = float(np.mean([s[1] for s in vt_scores]))

                fdict = dict(p["base_feats"])
                ctx_pk = fdict["ctx_prob_peak"]
                grid_pk = fdict["grid_prob_peak"]

                fdict["fine_prob_peak"] = fp_pk
                fdict["fine_prob_mean"] = fp_mean
                fdict["joint_prob_peak"] = jp_pk
                fdict["joint_prob_mean"] = jp_mean
                fdict["fine_frac_peak"] = ff_pk
                fdict["delta_ctx_minus_grid"] = float(ctx_pk - grid_pk)
                fdict["delta_fine_minus_grid"] = float(fp_pk - grid_pk)
                fdict["delta_joint_minus_ctx"] = float(jp_pk - ctx_pk)
                fdict["multiscale_geo_mean"] = float(
                    (max(ctx_pk, 1e-6) * max(grid_pk, 1e-6) * max(jp_pk, 1e-6))
                    ** (1.0 / 3.0)
                )

                feat_vec = np.array(
                    [fdict[name] for name in PROPOSAL_FEATURE_NAMES], dtype=np.float32
                )
                feat_vec = np.nan_to_num(feat_vec, nan=0.0, posinf=10.0, neginf=-10.0)

                slide_out.append(
                    {
                        "slide_id": sid,
                        "det_cx0": p["det_cx0"],
                        "det_cy0": p["det_cy0"],
                        "peak_cx0": p["peak_cx0"],
                        "peak_cy0": p["peak_cy0"],
                        "ctx_prob_peak": ctx_pk,
                        "ms_prob_peak": float(0.5 * (fp_pk + jp_pk)),
                        "features": feat_vec,
                    }
                )
            enriched[sid] = slide_out

    return enriched


def build_train_proposal_dataset_and_train_stage3(
    train_df: pd.DataFrame,
    slide_to_fold: dict,
    oof_stage2: dict,
    encoder_model: MultiScalePatchEncoder,
    base_lgbm_model: lgb.LGBMClassifier,
    calibrator: ProposalProbabilityCalibrator,
) -> tuple:
    """Train 5-fold LightGBM proposal scorer + logit calibrator on leak-free OOF proposals."""
    t0 = time.time()
    train_rows = train_df.to_dict(orient="records")
    tokens_by_slide = {
        r["slide_id"]: load_slide_tokens(r["slide_id"]) for r in train_rows
    }

    raw_props_by_slide = {}
    for r in train_rows:
        sid = r["slide_id"]
        raw_props_by_slide[sid] = extract_slide_candidate_proposals(
            r, tokens_by_slide[sid], oof_stage2[sid]
        )

    enriched_by_slide = enrich_slides_proposals_with_fine_crops(
        train_rows, raw_props_by_slide, tokens_by_slide, encoder_model
    )
    del tokens_by_slide, raw_props_by_slide
    gc.collect()

    X_list, y_list, w_list, fold_list = [], [], [], []
    p_ctx_list, p_ms_list = [], []

    for r in train_rows:
        assert r["split"] == "train"
        sid = r["slide_id"]
        props = enriched_by_slide.get(sid, [])
        if not props:
            continue

        label = int(r["label"])
        anno_status = str(r["annotation_status"])
        mpp_x, mpp_y = float(r["mpp_x"]), float(r["mpp_y"])
        f_id = slide_to_fold[sid]

        xml_data, lesions = None, []
        if label == 1:
            anno_path = os.path.join(TRAIN_ANNO_DIR, f"{sid}.pkl")
            if os.path.exists(anno_path):
                with open(anno_path, "rb") as af:
                    anno_obj = pickle.load(af)
                xml_data = anno_obj["xml_data"]
                lesions = anno_obj["lesions"]

        for p in props:
            if label == 0:
                y_val = 0
                w_val = 1.25
                keep = True
            else:
                if xml_data is None:
                    keep = False
                    y_val, w_val = 0, 1.0
                else:
                    frac, ctr = evaluate_patch_tumor_label(
                        p["det_cx0"],
                        p["det_cy0"],
                        fov_um=160.0,
                        mpp_x=mpp_x,
                        mpp_y=mpp_y,
                        xml_data=xml_data,
                        raster_res=32,
                    )
                    if ctr == 1 or frac >= 0.08:
                        l_cls = "macro"
                        best_d2 = float("inf")
                        for les in lesions:
                            bb = les["bbox_l0"]
                            pad = 200.0 / mpp_x
                            if (
                                bb[0] - pad <= p["det_cx0"] <= bb[2] + pad
                                and bb[1] - pad <= p["det_cy0"] <= bb[3] + pad
                            ):
                                d2 = (p["det_cx0"] - les["centroid_x0"]) ** 2 + (
                                    p["det_cy0"] - les["centroid_y0"]
                                ) ** 2
                                if d2 < best_d2:
                                    best_d2 = d2
                                    l_cls = les["lesion_class"]
                        if l_cls == "itc":
                            keep = False
                            y_val, w_val = 1, 0.5
                        else:
                            keep = True
                            y_val = 1
                            w_val = 2.0 if l_cls == "micro" else 1.0
                    else:
                        if anno_status == "partial":
                            keep = False
                            y_val, w_val = 0, 1.0
                        else:
                            keep = True
                            y_val = 0
                            w_val = 1.0

            if keep:
                X_list.append(p["features"])
                y_list.append(y_val)
                w_list.append(w_val)
                fold_list.append(f_id)
                p_ctx_list.append(p["ctx_prob_peak"])
                p_ms_list.append(p["ms_prob_peak"])

    X_prop = np.stack(X_list, axis=0).astype(np.float32)
    y_prop = np.array(y_list, dtype=np.int32)
    w_prop = np.array(w_list, dtype=np.float32)
    fold_prop = np.array(fold_list, dtype=np.int32)
    p_ctx_arr = np.array(p_ctx_list, dtype=np.float32)
    p_ms_arr = np.array(p_ms_list, dtype=np.float32)

    X_df = pd.DataFrame(X_prop, columns=PROPOSAL_FEATURE_NAMES)

    n_folds = TRAIN_CONFIG["n_cv_folds"]
    lgbm_fold_models = []
    oof_p_lgbm = np.zeros(len(y_prop), dtype=np.float32)

    for fold_idx in range(n_folds):
        tr_m = fold_prop != fold_idx
        va_m = fold_prop == fold_idx
        mdl = (
            base_lgbm_model
            if fold_idx == 0
            else build_proposal_lgbm_model({"random_state": SEED + 17 * fold_idx})
        )
        mdl.fit(
            X_df.iloc[tr_m],
            y_prop[tr_m],
            sample_weight=w_prop[tr_m],
            eval_set=[(X_df.iloc[va_m], y_prop[va_m])],
            eval_sample_weight=[w_prop[va_m]],
            callbacks=get_lgbm_fit_callbacks(),
        )
        oof_p_lgbm[va_m] = mdl.predict_proba(X_df.iloc[va_m])[:, 1].astype(np.float32)
        lgbm_fold_models.append(mdl)

    calibrator.fit(p_ctx_arr, p_ms_arr, oof_p_lgbm, y_prop, sample_weight=w_prop)
    oof_p_cal = calibrator.predict_proba(p_ctx_arr, p_ms_arr, oof_p_lgbm)

    ap_ctx = float(average_precision_score(y_prop, p_ctx_arr))
    ap_ms = float(average_precision_score(y_prop, p_ms_arr))
    ap_lgb = float(average_precision_score(y_prop, oof_p_lgbm))
    ap_cal = float(average_precision_score(y_prop, oof_p_cal))

    with open(MODEL_CONFIG["checkpoints"]["proposal_lgbm"], "wb") as lf:
        pickle.dump(
            {
                "models": lgbm_fold_models,
                "feature_names": PROPOSAL_FEATURE_NAMES,
                "oof_ap_lgbm": ap_lgb,
            },
            lf,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    with open(MODEL_CONFIG["checkpoints"]["calibrator"], "wb") as cf:
        pickle.dump(calibrator, cf, protocol=pickle.HIGHEST_PROTOCOL)

    print(
        f"[Stage 3] Trained 5-fold LightGBM + Calibrator in {time.time()-t0:.1f}s | "
        f"proposals={len(y_prop)} (pos={int(y_prop.sum())}, neg={int((y_prop==0).sum())}) | "
        f"OOF Proposal PR-AUC: ctx={ap_ctx:.4f}, fine_ms={ap_ms:.4f}, lgbm={ap_lgb:.4f}, calibrated={ap_cal:.4f} | "
        f"blend_w={np.round(calibrator.weights, 3).tolist()}, T={calibrator.temperature:.3f}"
    )
    return lgbm_fold_models, calibrator


def run_unified_inference_on_slides(
    slides_df: pd.DataFrame,
    encoder_model: MultiScalePatchEncoder,
    feature_scaler: RobustScaler,
    stage2_models: list,
    lgbm_models: list,
    calibrator: ProposalProbabilityCalibrator,
    split_tag: str,
) -> tuple:
    """Unified end-to-end detection pipeline executed identically on validation and test slides."""
    t0 = time.time()
    extract_and_cache_slide_tokens(
        slides_df, encoder_model, feature_scaler, split_tag=split_tag
    )

    rows = slides_df.to_dict(orient="records")
    tokens_by_slide = {}
    raw_props_by_slide = {}

    for r in rows:
        sid = r["slide_id"]
        tok = load_slide_tokens(sid)
        s2_pred = predict_slide_stage2_ensemble(tok, stage2_models)
        tokens_by_slide[sid] = tok
        raw_props_by_slide[sid] = extract_slide_candidate_proposals(r, tok, s2_pred)

    enriched_by_slide = enrich_slides_proposals_with_fine_crops(
        rows, raw_props_by_slide, tokens_by_slide, encoder_model
    )

    full_dets_by_slide = {}
    stage2_dets_by_slide = {}
    min_conf = TRAIN_CONFIG["min_det_confidence"]

    for r in rows:
        sid = r["slide_id"]
        w0, h0 = int(r["width_l0"]), int(r["height_l0"])
        props = enriched_by_slide.get(sid, [])
        if not props:
            full_dets_by_slide[sid] = []
            stage2_dets_by_slide[sid] = []
            continue

        X_mat = np.stack([p["features"] for p in props], axis=0).astype(np.float32)
        X_df = pd.DataFrame(X_mat, columns=PROPOSAL_FEATURE_NAMES)

        p_lgb_sum = np.zeros(len(props), dtype=np.float64)
        for lm in lgbm_models:
            p_lgb_sum += lm.predict_proba(X_df)[:, 1]
        p_lgb = (p_lgb_sum / len(lgbm_models)).astype(np.float32)

        p_ctx = np.array([p["ctx_prob_peak"] for p in props], dtype=np.float32)
        p_ms = np.array([p["ms_prob_peak"] for p in props], dtype=np.float32)
        p_final = calibrator.predict_proba(p_ctx, p_ms, p_lgb)

        full_dets = []
        s2_dets = []
        for p, pf, pc in zip(props, p_final, p_ctx):
            x_int = int(np.clip(round(p["det_cx0"]), 0, w0 - 1))
            y_int = int(np.clip(round(p["det_cy0"]), 0, h0 - 1))

            pf_val = float(np.clip(pf, 0.0, 1.0))
            if math.isfinite(pf_val) and pf_val >= min_conf:
                full_dets.append([round(pf_val, 6), x_int, y_int])

            pc_val = float(np.clip(pc, 0.0, 1.0))
            if math.isfinite(pc_val) and pc_val >= min_conf:
                s2_dets.append([round(pc_val, 6), x_int, y_int])

        full_dets.sort(key=lambda d: d[0], reverse=True)
        s2_dets.sort(key=lambda d: d[0], reverse=True)
        full_dets_by_slide[sid] = full_dets[: TRAIN_CONFIG["max_proposals_per_slide"]]
        stage2_dets_by_slide[sid] = s2_dets[: TRAIN_CONFIG["max_proposals_per_slide"]]

    del tokens_by_slide, raw_props_by_slide, enriched_by_slide
    gc.collect()

    n_total_dets = sum(len(v) for v in full_dets_by_slide.values())
    n_nonempty = sum(1 for v in full_dets_by_slide.values() if len(v) > 0)
    print(
        f"[Inference] {split_tag}: {len(rows)} slides processed in {time.time()-t0:.1f}s | "
        f"non_empty_slides={n_nonempty}/{len(rows)} | total_detections={n_total_dets} "
        f"(avg={n_total_dets/max(1, len(rows)):.2f}/slide)"
    )
    return full_dets_by_slide, stage2_dets_by_slide


def write_detections_csv(
    ordered_slide_ids: list,
    dets_by_slide: dict,
    out_csv_path: str,
    catalog_lookup: dict = None,
) -> None:
    """Write competition-format slide_id,detections CSV using json.dumps and csv.writer."""
    with open(out_csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["slide_id", "detections"])
        for sid in ordered_slide_ids:
            raw_dets = dets_by_slide.get(sid, [])
            clean_dets = []
            w0, h0 = None, None
            if catalog_lookup is not None and sid in catalog_lookup:
                w0 = int(catalog_lookup[sid]["width_l0"])
                h0 = int(catalog_lookup[sid]["height_l0"])
            for item in raw_dets:
                p, x, y = float(item[0]), int(round(item[1])), int(round(item[2]))
                if not math.isfinite(p):
                    continue
                p = float(np.clip(p, 0.0, 1.0))
                x = max(0, x)
                y = max(0, y)
                if w0 is not None and h0 is not None:
                    x = min(x, w0 - 1)
                    y = min(y, h0 - 1)
                clean_dets.append([round(p, 6), x, y])
            writer.writerow([sid, json.dumps(clean_dets, separators=(",", ":"))])


def evaluate_official_validation_froc(csv_path: str, output_json_path: str) -> dict:
    """Invoke the official fixed-validation CAMELYON16 FROC scorer without modification."""
    scorer_path = TRAIN_CONFIG["official_scorer_path"]
    subprocess.run(
        [
            sys.executable,
            scorer_path,
            "--submission",
            csv_path,
            "--output",
            output_json_path,
        ],
        check=True,
    )
    with open(output_json_path, "r") as jf:
        res = json.load(jf)
    return res


# ==============================================================================
# 10. Main End-to-End Pipeline Execution
# ==============================================================================
def main() -> None:
    seed_everything(SEED)

    # Save configuration artifacts for full auditability
    with open(ARTIFACT_PATHS["data_config"], "w") as cfg_fp:
        json.dump(
            {
                "DATA_CONFIG": DATA_CONFIG,
                "ARTIFACT_PATHS": ARTIFACT_PATHS,
                "PATCH_FEATURE_NAMES": PATCH_FEATURE_NAMES,
            },
            cfg_fp,
            indent=2,
        )
    with open(MODEL_CONFIG["checkpoints"]["model_config"], "w") as mf:
        json.dump(
            {
                "MODEL_CONFIG": MODEL_CONFIG,
                "PROPOSAL_FEATURE_NAMES": PROPOSAL_FEATURE_NAMES,
            },
            mf,
            indent=2,
        )

    # ---- Step 1: Data Processing & Feature Engineering ----
    train_manifest_full, all_slides_manifest = load_manifests_strict_splits()
    slide_catalog_df = build_slide_catalog(all_slides_manifest)
    train_patches_df, patch_feature_scaler = build_training_patch_dataset(
        slide_catalog_df
    )

    train_slides_catalog = slide_catalog_df[
        slide_catalog_df["split"] == "train"
    ].reset_index(drop=True)
    val_slides_catalog = slide_catalog_df[
        slide_catalog_df["split"] == "validation"
    ].reset_index(drop=True)
    test_slides_catalog = slide_catalog_df[
        slide_catalog_df["split"] == "test"
    ].reset_index(drop=True)

    assert set(train_patches_df["slide_id"]).issubset(
        set(train_slides_catalog["slide_id"])
    ), "Leakage detected!"
    assert (
        len(
            set(train_patches_df["slide_id"]).intersection(
                set(val_slides_catalog["slide_id"])
            )
        )
        == 0
    )
    assert (
        len(
            set(train_patches_df["slide_id"]).intersection(
                set(test_slides_catalog["slide_id"])
            )
        )
        == 0
    )
    assert not np.isnan(
        train_patches_df[[f"scaled_{c}" for c in PATCH_FEATURE_NAMES]].to_numpy()
    ).any()

    sample_ds = MultiScalePatchDataset(train_patches_df.iloc[:4], augment=True)
    sample_item = sample_ds[0]
    print(
        f"[Step 1] Ready | train_slides={len(train_slides_catalog)} | val_slides={len(val_slides_catalog)} | "
        f"test_slides={len(test_slides_catalog)} | train_patches={len(train_patches_df)} | "
        f"sample_shapes: grid={tuple(sample_item['img_grid'].shape)}, "
        f"fine={tuple(sample_item['img_fine'].shape)}, feat={tuple(sample_item['features'].shape)}"
    )
    del sample_ds, sample_item
    gc.collect()

    # ---- Step 2: Instantiate Models, Criteria & Sanity Check ----
    patch_encoder_model = MultiScalePatchEncoder(MODEL_CONFIG["patch_model"]).to(DEVICE)
    patch_criterion = MultiScalePatchLoss(MODEL_CONFIG["patch_model"])
    patch_model_ema = ModelEMA(
        patch_encoder_model, decay=MODEL_CONFIG["patch_model"]["ema_decay"]
    )

    slide_transformer_model = SlideContext2DSpatialTransformer(
        MODEL_CONFIG["slide_model"]
    ).to(DEVICE)
    slide_criterion = SlideContextLoss(MODEL_CONFIG["slide_model"])

    proposal_lgbm_model = build_proposal_lgbm_model()
    proposal_calibrator = ProposalProbabilityCalibrator()

    patch_encoder_model.eval()
    slide_transformer_model.eval()
    with torch.no_grad():
        g_img = torch.randn(2, 3, 224, 224, device=DEVICE)
        f_img = torch.randn(2, 3, 224, 224, device=DEVICE)
        tab = torch.randn(2, len(PATCH_FEATURE_NAMES), device=DEVICE)
        p_out = patch_encoder_model(g_img, f_img, tab)
        p_loss, _ = patch_criterion(
            p_out,
            torch.tensor([1.0, 0.0], device=DEVICE),
            torch.tensor([0.8, 0.0], device=DEVICE),
            torch.tensor([0.9, 0.0], device=DEVICE),
        )
        assert torch.isfinite(p_loss), "Non-finite Stage-1 sanity loss"
    del g_img, f_img, tab, p_out, p_loss
    gc.collect()

    # ---- Step 3: Stage 1/2/3 Training, Official Validation & Test Inference ----
    ema_patch_encoder, _ = train_stage1_patch_encoder(
        train_slides_catalog,
        train_patches_df,
        patch_encoder_model,
        patch_model_ema,
        patch_criterion,
    )

    extract_and_cache_slide_tokens(
        train_slides_catalog,
        ema_patch_encoder,
        patch_feature_scaler,
        split_tag="train",
    )

    stage2_fold_models, slide_to_fold, oof_stage2 = train_stage2_slide_transformer_cv(
        train_slides_catalog,
        slide_transformer_model,
        slide_criterion,
    )

    lgbm_fold_models, fitted_calibrator = build_train_proposal_dataset_and_train_stage3(
        train_slides_catalog,
        slide_to_fold,
        oof_stage2,
        ema_patch_encoder,
        proposal_lgbm_model,
        proposal_calibrator,
    )

    catalog_lookup = {
        r["slide_id"]: r for r in slide_catalog_df.to_dict(orient="records")
    }

    # Official Fixed-Validation Inference & FROC Scoring
    val_full_dets, val_s2_dets = run_unified_inference_on_slides(
        val_slides_catalog,
        ema_patch_encoder,
        patch_feature_scaler,
        stage2_fold_models,
        lgbm_fold_models,
        fitted_calibrator,
        split_tag="validation",
    )

    val_ordered_ids = (
        train_manifest_full[train_manifest_full["split"] == "validation"]["slide_id"]
        .tolist()
    )
    write_detections_csv(
        val_ordered_ids,
        val_full_dets,
        TRAIN_CONFIG["val_pred_csv"],
        catalog_lookup=catalog_lookup,
    )
    write_detections_csv(
        val_ordered_ids,
        val_s2_dets,
        TRAIN_CONFIG["val_ablation_csv"],
        catalog_lookup=catalog_lookup,
    )

    val_score_res = evaluate_official_validation_froc(
        TRAIN_CONFIG["val_pred_csv"], TRAIN_CONFIG["val_score_json"]
    )
    validation_froc = float(val_score_res["score"])

    # Test Inference & Submission Generation
    test_full_dets, _ = run_unified_inference_on_slides(
        test_slides_catalog,
        ema_patch_encoder,
        patch_feature_scaler,
        stage2_fold_models,
        lgbm_fold_models,
        fitted_calibrator,
        split_tag="test",
    )

    test_manifest_df = pd.read_csv(os.path.join(DATA_CONFIG["input_dir"], "test.csv"))
    test_ordered_ids = test_manifest_df["slide_id"].tolist()
    write_detections_csv(
        test_ordered_ids,
        test_full_dets,
        TRAIN_CONFIG["submission_csv"],
        catalog_lookup=catalog_lookup,
    )

    sub_check = pd.read_csv(TRAIN_CONFIG["submission_csv"])
    assert list(sub_check.columns) == ["slide_id", "detections"]
    assert sub_check["slide_id"].tolist() == test_ordered_ids
    assert len(sub_check) == len(test_ordered_ids)

    print(f"Final Validation Score: {validation_froc}")


if __name__ == "__main__":
    main()