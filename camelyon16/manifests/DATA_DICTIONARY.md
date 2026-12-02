# CAMELYON16 manifest fields

`train.csv` contains the original 270 training slides, including our fixed validation subset. `test.csv` contains 129 test slides.

| Field | Meaning |
| --- | --- |
| slide_id | Original slide basename without `.tif`; loading/output ID, not a feature. |
| split | `train` (216 slides) or `validation` (54 slides); present only in train.csv. |
| image_uri | Complete anonymous S3 URI of one whole-slide TIFF. |
| image_size_bytes | Stored compressed size from the S3 listing; not a pixel dimension. |
| label | Slide-level class: 0=normal, 1=contains tumor; training manifest only. |
| tumor_type | Largest lesion category: negative, micro, macro; not a patch label. |
| center_id | Source center code 0 or 1; splitting metadata, not an inference feature. |
| annotation_uri | Training/validation ASAP XML URI; empty for normal slides. |
| annotation_size_bytes | XML object size; empty when no XML is expected. |
| annotation_status | complete, partial, or negative; complete means not listed as partial upstream. |
| detections | Submission only: JSON list of [confidence,x,y] triples; [] means no detections. |

XML layout: `ASAP_Annotations/Annotations/Annotation/Coordinates/Coordinate`; polygon group is `Annotation@PartOfGroup`, and vertices have `Order`, `X`, `Y` attributes. Tumor polygons minus Exclusion polygons define annotated tumor regions. Coordinates use full-resolution level-0 pixels (X=column, Y=row), upper-left origin. Obtain dimensions, level downsample factors and physical spacing from the image header at runtime.

For partial annotations, unmarked tissue is not reliably normal. All 20 such slides are in split=train. Validation annotations are for scoring only: inference must not inspect them or use them to choose image regions. No real-patient grouping is available.

Test rows intentionally omit labels and annotation metadata. The upstream bucket is public: test XML, masks and label tables must not be used by the agent. Upstream precomputed training masks are also excluded so that XML-based data preparation remains part of the task.

Read directly from the supplied bucket locations. No local image directory is provided. The original test_049 duplicate is excluded; normal_086 was corrected to tumor_111 upstream.
