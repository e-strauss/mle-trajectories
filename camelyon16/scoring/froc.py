"""Remote CAMELYON16 scoring; masks are used only inside the evaluator.

ASAP TIFFImage reads XResolution as float32 pixels/cm. MultiResolutionImage
getLevelDownsample uses float32(width0)/widthN, not the X/Y average.
Sources: source_metadata/evaluate.py and computationalpathologygroup/ASAP
multiresolutionimageinterface/{TIFFImage,MultiResolutionImage}.cpp.
"""
import bisect
import csv
import json
from pathlib import Path

import fsspec
import numpy as np
import scipy.ndimage
import skimage.measure
import tifffile
from unpack_submission import read_submission

LEVEL = 5
BASE_URL = 'https://camelyon-dataset.s3.us-west-2.amazonaws.com/CAMELYON16'


def open_remote(url):
    # Bounded RAM cache only; no filecache/simplecache or local whole-slide file.
    return fsspec.open(url, block_size=262144, cache_type='blockcache',
                       cache_options={'maxblocks': 32}, client_kwargs={'trust_env': True})


def mask_geometry(tif):
    pages = [p for p in tif.pages if p.is_tiled]
    if len(pages) <= LEVEL:
        raise ValueError('Mask lacks the official evaluation level 5')
    p0, p5 = pages[0], pages[LEVEL]
    if int(p0.tags['ResolutionUnit'].value) != 3:
        raise ValueError('Expected ASAP mask resolution in pixels/cm')
    num, den = p0.tags['XResolution'].value
    spacing = 10000.0 / float(np.float32(num / den))
    downsample = float(np.float32(p0.imagewidth) / np.float32(p5.imagewidth))
    return p0.imagewidth, p0.imagelength, spacing, downsample, p5


def evaluation_mask(image, spacing, downsample, include_itcs=False):
    # Exact operations and inequalities from the supplied reference evaluator.
    distance = scipy.ndimage.distance_transform_edt(np.not_equal(image, 2))
    level_spacing = spacing * downsample
    binary = np.less(distance, 75.0 / (level_spacing * 2.0))
    del distance
    labels = skimage.measure.label(scipy.ndimage.binary_fill_holes(binary), connectivity=2)
    regions = skimage.measure.regionprops(labels)
    ignored = set() if include_itcs else {
        i + 1 for i, region in enumerate(regions)
        if region.major_axis_length < (200.0 + 75.0) / level_spacing
    }
    return labels, ignored


def rescale_detections(detections, width, height, downsample, shape):
    result = []
    for p, x, y in detections:
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(f'Detection {(x, y)} lies outside level-0 slide {(width, height)}')
        row, col = round(y / downsample), round(x / downsample)
        if not (0 <= row < shape[0] and 0 <= col < shape[1]):
            # The upstream would index out of bounds. Reject rather than clip,
            # which could falsely turn an invalid point into a tumor hit.
            raise ValueError('Detection rounds outside evaluation mask; move it within the image')
        result.append((p, row, col))
    return result


def score_rows(submission, rows, progress=True):
    """Score every manifest row, including normal slides and empty detections."""
    expected = [row['slide_id'] for row in rows]
    # Reuse the strict container validator without creating a second manifest.
    import tempfile
    with tempfile.TemporaryDirectory() as temp:
        manifest = Path(temp) / 'manifest.csv'
        with manifest.open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['slide_id'])
            writer.writerows([[value] for value in expected])
        detections = read_submission(Path(submission), manifest)
    data = {}
    for i, row in enumerate(rows, 1):
        slide_id = row['slide_id']
        if progress:
            print(f'Scoring {i}/{len(rows)}: {slide_id}', flush=True)
        with open_remote(f'{BASE_URL}/masks/{slide_id}_mask.tif') as handle:
            with tifffile.TiffFile(handle) as tif:
                width, height, spacing, downsample, page = mask_geometry(tif)
                points = rescale_detections(detections[slide_id], width, height, downsample,
                                            (page.imagelength, page.imagewidth))
                if int(row['label']):
                    raw = page.asarray(maxworkers=1).squeeze()
                    labels, itcs = evaluation_mask(raw, spacing, downsample)
                    del raw
                else:
                    labels, itcs = None, set()
        fps, tps, count = compute_probabilities(points, labels, itcs)
        data[slide_id] = {'fp': fps, 'tp': tps, 'count': int(count)}
        del labels
    if not data or sum(item['count'] for item in data.values()) == 0:
        raise ValueError('FROC requires at least one non-ITC lesion in the evaluation cohort')
    fps, sensitivities = compute_froc(data)
    return {'score': float(compute_score(fps, sensitivities)), 'slide_count': len(data),
            'lesion_count': sum(v['count'] for v in data.values()),
            'average_fps': [float(v) for v in fps],
            'sensitivities': [float(v) for v in sensitivities]}

# The following three functions are copied verbatim from the upstream source.

def compute_probabilities(detection_items, evaluation_mask, itc_labels):
    """
    Generate true positive and false positive stats for the analyzed image.

    Args:
        detection_items (list): List of (probability, row coordinate, column coordinate) detection items.
        evaluation_mask (np.ndarray, None): Evaluation mask.
        itc_labels (set): Set of ITC labels.

    Returns:
        (list, list, int): List of false positive, and list of true positive detection probabilities, and the number of non ITC tumors.
    """

    # Check if the slide contains tumor: there is a mask available.
    #
    if evaluation_mask is not None:
        # Initialize result.
        #
        max_label = evaluation_mask.max()
        fp_probs = []
        tp_probs = [0.0] * (max_label + 1)

        # Check if the detection hit a a tumor area or normal tissue, but discard the ITC results.
        #
        for detection in detection_items:
            hit_label = evaluation_mask[detection[1:]]

            if hit_label == 0:
                fp_probs.append(detection[0])

            elif hit_label not in itc_labels:
                if tp_probs[hit_label] < detection[0]:
                    tp_probs[hit_label] = detection[0]

        # Calculate the number of tumor areas.
        #
        number_of_tumors = max_label - len(itc_labels)

    else:
        # Initialize result.
        #
        fp_probs = []
        tp_probs = [0.0]

        # This slide does contain tumor, all detections are false positive.
        #
        for detection in detection_items:
            fp_probs.append(detection[0])

        # THe number of tumors is 0.
        #
        number_of_tumors = 0

    # Drop the first, unused probability.
    #
    tp_probs = tp_probs[1:]

    return fp_probs, tp_probs, number_of_tumors

def compute_froc(froc_data):
    """
    Generates the data required for plotting the FROC curve.

    Args:
        froc_data (dict):      Contains the list of TPs, FPs, number of tumors in each image

    Returns:
        (list, list):  A list of the average number of false positives per image for different thresholds,
            and a list of overall sensitivity of the system for different thresholds.
    """

    # Aggregate the results over all the images.
    #
    aggregated_fps = [prob for froc_item in froc_data.values() for prob in froc_item['fp']]
    aggregated_tps = [prob for froc_item in froc_data.values() for prob in froc_item['tp']]
    all_probs = sorted(set(aggregated_fps + aggregated_tps) - {0.0})
    image_count = len(froc_data)
    total_tumor_count = sum(froc_item['count'] for froc_item in froc_data.values())

    # Count item counts with increasing thresholds.
    #
    aggregated_fps = np.asarray(a=aggregated_fps, dtype=np.float64)
    aggregated_tps = np.asarray(a=aggregated_tps, dtype=np.float64)

    total_fps = []
    total_tps = []
    for threshold in all_probs:
        total_fps.append(np.greater_equal(aggregated_fps, threshold).sum())
        total_tps.append(np.greater_equal(aggregated_tps, threshold).sum())

    total_fps.append(0)
    total_tps.append(0)

    # Finalize the values.
    #
    total_fps = [count / image_count for count in total_fps]
    total_sensitivity = [count / total_tumor_count for count in total_tps]

    return total_fps, total_sensitivity

def compute_score(average_fps, sensitivities):
    """
    Compute the second evaluation metric of the challenge: average sensitivity at 6 predefined false
    positive rates: 1/4, 1/2, 1, 2, 4, and 8 FPs per whole slide image.

    Args:
        average_fps (list): List of the average number of false positives per image for different thresholds.
        sensitivities (list): List of overall sensitivity of the system for different thresholds.

    Returns:
        float: Computed score.
    """

    average_fps_r = list(reversed(average_fps))
    sensitivities_r = list(reversed(sensitivities))

    threshold_count = len(sensitivities_r)
    target_fp_items = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]

    target_sum = sum(sensitivities_r[min(bisect.bisect_left(average_fps_r, target_fp), threshold_count - 1)] for target_fp in target_fp_items)

    return target_sum / len(target_fp_items)
