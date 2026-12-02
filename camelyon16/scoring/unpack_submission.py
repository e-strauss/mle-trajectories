#!/usr/bin/env python3
"""Validate a single-file detection submission and unpack the official CSVs.

No images are read. Coordinate upper bounds require a separate image-aware
check; this converter only validates IDs, JSON, confidence and coordinate types.
"""

import argparse
import csv
import json
import math
from pathlib import Path


def read_submission(submission, manifest):
    with manifest.open(newline="", encoding="utf-8") as handle:
        expected = [row["slide_id"] for row in csv.DictReader(handle)]
    if len(expected) != len(set(expected)) or not expected:
        raise ValueError("Manifest must contain distinct slide IDs")
    with submission.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["slide_id", "detections"]:
            raise ValueError("Expected columns slide_id,detections")
        rows = list(reader)
    if [row["slide_id"] for row in rows] != expected:
        raise ValueError("Submission IDs must match the manifest exactly, in order")
    result = {}
    for row in rows:
        if set(row) != {"slide_id", "detections"}:
            raise ValueError("Malformed CSV row")
        values = json.loads(row["detections"])
        if not isinstance(values, list):
            raise ValueError("detections must be a JSON list")
        for triple in values:
            if not isinstance(triple, list) or len(triple) != 3:
                raise ValueError("Each detection must be [p,x,y]")
            p, x, y = triple
            if type(p) not in (float, int) or not math.isfinite(p) or not 0 <= p <= 1:
                raise ValueError("Confidence must be finite and in [0,1]")
            if any(type(coordinate) is not int or coordinate < 0 for coordinate in (x, y)):
                raise ValueError("Coordinates must be nonnegative integers")
        slide_id = row["slide_id"]
        if Path(slide_id).name != slide_id or slide_id in {".", ".."}:
            raise ValueError("Invalid slide ID")
        result[slide_id] = values
    return result


def unpack(submission, manifest, output):
    detections = read_submission(submission, manifest)
    output.mkdir(parents=True, exist_ok=False)
    for slide_id, values in detections.items():
        with (output / f"{slide_id}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["p", "x", "y"])
            writer.writerows(values)
    return len(detections)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    count = unpack(args.submission, args.manifest, args.output)
    print(f"Wrote {count} per-slide detection CSVs to {args.output}")
