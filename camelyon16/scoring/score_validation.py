#!/usr/bin/env python3
"""Score only the fixed 54-slide validation split. Never reads test labels."""
import argparse
import csv
import json
from pathlib import Path
from froc import score_rows
ROOT = Path(__file__).resolve().parents[1]


def score_validation(submission):
    with (ROOT / 'manifests/train.csv').open(newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['split'] == 'validation']
    if len(rows) != 54 or any(r['annotation_status'] == 'partial' for r in rows):
        raise ValueError('Fixed validation split has changed')
    return score_rows(submission, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submission', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = score_validation(args.submission)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(f"Final Validation Score: {result['score']}")
