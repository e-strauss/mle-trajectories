# CAMELYON16

Original lymph-node whole-slide images from the public
`s3://camelyon-dataset/CAMELYON16` bucket in `us-west-2`. The task is lesion
detection: predict confidence-scored locations in level-0 pixel coordinates.
Agents build their own tissue selection, patch extraction, XML-based region
labels, models and whole-slide inference. Images are tiled, multi-resolution
TIFF/BigTIFF files; no extracted patches or embeddings are supplied.

| Partition | Slides | Purpose |
| --- | --- | --- |
| Fitting | 216 | Train models and learned preprocessing |
| Validation | 54 | Fixed slide-disjoint model selection |
| Test | 129 | Original challenge test slides; final evaluation only |

The 270 original training slides are split by center and lesion class. All 20
partially annotated positives stay in fitting; unannotated areas on these
slides cannot automatically be treated as normal. XML tumor polygons and
exclusion polygons use level-0 coordinates. Geometry and physical pixel
spacing must be obtained from each image header.

The current release removes duplicate `test_049` and includes corrected
`tumor_111`. The stored images total **752,504,810,458 bytes**, about **753 GB**:
531,837,796,382 training bytes and 220,667,014,076 test bytes. Images are read
directly from the bucket rather than staged as a local whole-slide dataset.

## Task files

[manifests/](manifests/) contains the exact small files provided to both runs:
`train.csv` with the fixed split and XML locations, `test.csv` with image
locations only, `sample_submission.csv`, `dataset_info.csv`, the data dictionary
and the upstream evaluation reference. These are metadata, not image data.
Each run also contains its original `task_description.txt`, including its own
resource budget.

To recreate the agent's relative input layout, from this dataset directory:

```bash
mkdir -p input
cp manifests/* input/
```

This only copies the supplied metadata. Image access is anonymous; no Google
API credits or AWS credentials are needed to read the public bucket.

## Evaluation

The primary metric is CAMELYON16 lesion-detection **FROC**, the mean lesion
sensitivity at 0.25, 0.5, 1, 2, 4 and 8 false positives per slide. It is not the
separate slide-classification AUROC metric. Validation uses our fixed 54-slide
split; final testing uses the original 129-slide test cohort. The scorer follows
the reference mask construction, physical-spacing tolerance and isolated-tumor-cell
exclusion. Submissions contain one row per slide and a JSON list of `[p,x,y]`
detections, including `[]` for slides with no detections.

[scoring/score_validation.py](scoring/score_validation.py) is the supplied
validation scorer with its manifest path adjusted for this collection. The
scoring implementation and submission validator are unchanged. Scoring needs
`fsspec`, `aiohttp`, `numpy`, `scipy`, `scikit-image`, `tifffile` and `imagecodecs`;
it reads remote evaluation masks into RAM. Those masks are evaluator inputs,
not permitted training or inference inputs. Test labels are not included here.


## Data sources

- [CAMELYON16 challenge data](https://camelyon16.grand-challenge.org/Data/)
- [Public CAMELYON bucket](https://registry.opendata.aws/camelyon/)
- [Dataset release notes](https://camelyon-dataset.s3.us-west-2.amazonaws.com/CAMELYON16/README.md)
- [Challenge evaluation](https://camelyon16.grand-challenge.org/Evaluation/)
