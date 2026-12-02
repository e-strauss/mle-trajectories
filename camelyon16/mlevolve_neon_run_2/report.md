# MLEvolve — Neon run 2

24-hour total budget including 15 minutes reserved for test scoring; four-hour pipeline timeout, two workers on socket 0 with GPUs 0 and 1 and separate working folders. Stopped at user request after about 16h04m when Google credits ran out. Twelve completed attempts: five valid and seven failed; two interrupted scripts are retained separately and excluded from lineage counts. Best validation FROC 0.742424; final test FROC 0.693953 was later measured from the saved submission. The 1000-step setting was a ceiling; time was the budget.

Best completed pipeline: [9534748e67454870b590fc4673531f9a](pipelines/0010_9534748e67454870b590fc4673531f9a.py) (validation FROC **0.742424**). The same original code is available as [best_solution.py](best_solution.py).

Test FROC: **0.693953**, scored from the existing submission without rerunning the pipeline.

| Attempt | Pipeline | Stage | Result | Validation FROC | Execution |
| --- | --- | --- | --- | --- | --- |
| 1 | [603b65c5](pipelines/0001_603b65c5555745eda326e4ea3cb860d8_buggy.py) | draft | RuntimeError | — | 0.0 min |
| 2 | [52d8cc8d](pipelines/0002_52d8cc8d657e4e3f915a85728c112586_buggy.py) | debug | KeyError | — | 3.9 min |
| 3 | [7f94c64f](pipelines/0003_7f94c64fd57c4783ae18771435703ce9_buggy.py) | debug | ValueError | — | 27.6 min |
| 4 | [e8ebc1d9](pipelines/0004_e8ebc1d917094e54a1d5cb0053f2b631.py) | draft | valid | 0.4116161616161616 | 128.0 min |
| 5 | [10fd367b](pipelines/0005_10fd367b741741b4a88738bf55c6dd8a_buggy.py) | debug | KeyError | — | 131.5 min |
| 6 | [09942acb](pipelines/0006_09942acb5ae74ed1a115f9acd9ac8dbc_buggy.py) | draft | RuntimeError | — | 0.0 min |
| 7 | [e9551eca](pipelines/0007_e9551eca70cd46f0bb209f119495c151.py) | improve | valid | 0.3863636363636364 | 172.5 min |
| 8 | [8f99c714](pipelines/0008_8f99c714fad04440b5a145c5309eafb6_buggy.py) | debug | TimeoutError | — | 240.0 min |
| 9 | [4456b8aa](pipelines/0009_4456b8aabea347fca1d5469752e90ee3.py) | improve | valid | 0.6464646464646464 | 197.7 min |
| 10 | [9534748e](pipelines/0010_9534748e67454870b590fc4673531f9a.py) | debug | valid | 0.7424242424242425 | 129.4 min |
| 11 | [b9e57456](pipelines/0011_b9e57456eb414566a3d7f3b7f21e1045_buggy.py) | improve | TimeoutError | — | 240.1 min |
| 12 | [962892e3](pipelines/0012_962892e3bc04402598bb05e2f96da5c3.py) | improve | valid | 0.6742424242424242 | 216.5 min |

The journal retains the search tree, agent plans, validation results, timings and the tail of execution output. Failed scripts retain their original errors.

Original run on this machine: `/data/estrauss-ldap/camelyon16-v2/runs/20261126_213913_camelyon16-v2-neon-24h-2workers`.
Saved predictions and model weights remain in that run; they are not included in this collection.

Interrupted scripts had no completed result when the run was stopped. These are the executor-written files, including its CPU-affinity and output-path adjustments:

- [203f909b72584c76adfd993605e060b5](interrupted/203f909b72584c76adfd993605e060b5/runfile_1.py)
- [bc27257907644f78afc5c9415c9897e1](interrupted/bc27257907644f78afc5c9415c9897e1/runfile_0.py)
