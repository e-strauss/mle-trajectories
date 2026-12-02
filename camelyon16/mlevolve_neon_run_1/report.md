# MLEvolve — Neon run 1

Five-step trial, one worker on socket 0 / GPU 0, two-hour pipeline timeout and 12-hour total budget. All five attempts completed: three valid, two timed out. Search took about 9h43m; final test FROC was computed after validation-based selection.

Best completed pipeline: [3b14f07c6ba04ffe8ead126b57f7045a](pipelines/0005_3b14f07c6ba04ffe8ead126b57f7045a.py) (validation FROC **0.515152**). The same original code is available as [best_solution.py](best_solution.py).

Test FROC: **0.320796**.

| Attempt | Pipeline | Stage | Result | Validation FROC | Execution |
| --- | --- | --- | --- | --- | --- |
| 1 | [21e2d92d](pipelines/0001_21e2d92d0aa94ce1af3d4df128fdb08a_buggy.py) | draft | TimeoutError | — | 120.0 min |
| 2 | [abeb8ebf](pipelines/0002_abeb8ebfa2c144d58d31c738bfcea3bd.py) | debug | valid | 0.41919191919191917 | 48.1 min |
| 3 | [4968d192](pipelines/0003_4968d192fb394e92844e19baf613c5b3.py) | improve | valid | 0.48484848484848486 | 105.6 min |
| 4 | [fc0bc9dd](pipelines/0004_fc0bc9ddd9364dca9bba4c87eecbdbd0_buggy.py) | improve | TimeoutError | — | 120.1 min |
| 5 | [3b14f07c](pipelines/0005_3b14f07c6ba04ffe8ead126b57f7045a.py) | debug | valid | 0.5151515151515151 | 96.7 min |

The journal retains the search tree, agent plans, validation results, timings and the tail of execution output. Failed scripts retain their original errors.

Original run on this machine: `/data/estrauss-ldap/camelyon16-v2/runs/20261126_111002_camelyon16-v2-neon-5step`.
Saved predictions and model weights remain in that run; they are not included in this collection.
