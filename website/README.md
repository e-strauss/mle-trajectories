# website

A browser interface over the whole corpus: every dataset and agent run, what
state each is in (lineage, skrub plans, runtime measurements, data), and —
growing from here — the analyses `tools/pipeline_analyzer` produces, across runs
rather than one static report per run.

```
website/
    run.sh              start both processes
    backend/            Python: the corpus registry + a JSON API (FastAPI)
        registry.py     reads dataset.toml / run.toml, derives everything else,
                        picks the source / runtime store a view uses
        app.py          /api/corpus, /api/runs/<dataset>/<run>[/tree|/runtime/<store>|/analysis/<source>]
        tree.py         search tree (graphviz), from the lineage alone
        runtime_profile.py  per-pipeline and per-operator time, from a runtime store
        code_analysis.py    static code features of the original scripts (tools/code_stats)
        worker.py       operator analysis of one run+source, in its own process
        jobs.py         starts workers, caches their results in website/.cache/
        actions.py      long-running actions (build sample, runtime sweep): builds
                        the command, runs it detached, tracks it in website/.cache/actions/
        __main__.py     serves the API on a private unix socket
    frontend/           Next.js (App Router, TypeScript), plain CSS
        proxy.ts        optimistic login gate
        lib/dal.ts      the only code that calls the API; re-checks the session
        lib/capabilities.ts   what each action needs, and why it is unavailable
        components/explorer/  the operator explorer (engine.js ported from
                        tools/pipeline_analyzer/explorer.js)
        components/actions/   the actions panel: sample and sweep forms, job cards
        components/     search tree + analyses, runtime profile, source pickers
        app/(main)/     corpus page, run page, jobs page
        app/login/      login form
```

## Setup (once)

Node is not installed system-wide on the node; it lives in `~/.local/opt/node`
(the official prebuilt linux-x64 tarball, symlinked into `~/.local/bin`).

```bash
uv sync --group website                     # fastapi + uvicorn
(cd website/frontend && npm ci)
(cd website/frontend && npm run set-password)   # the login; writes .env.local (0600)
```

## Run

```bash
website/run.sh          # development: API and frontend reload on code changes
website/run.sh prod     # production build, then serve it
```

On the laptop (inside the VPN), open a tunnel and browse to
<http://localhost:3000>:

```bash
ssh -N -L 3000:localhost:3000 <node>
```

`PORT=3100 website/run.sh` changes the port (tunnel to the same one).

## Security model

- **Nothing listens on the network.** The frontend binds `127.0.0.1` only; the
  SSH tunnel is the way in. The API has no TCP port at all: it listens on a unix
  socket inside a `0700` directory (`$XDG_RUNTIME_DIR/mle-trajectories/`), so
  other users of the node cannot reach it.
- **One login**, because other users of the node *can* reach `127.0.0.1:3000`:
  scrypt-hashed password in `frontend/.env.local` (gitignored, mode 0600), a
  signed `HttpOnly`, `SameSite=Strict` session cookie (7 days; `set-password`
  rotates the secret and so signs everyone out), 1 s delay per failed attempt and
  a 5-minute lockout after 5 failures in 15 minutes.
- Session checked twice: optimistically in `proxy.ts`, and authoritatively in
  `lib/dal.ts` before every API call. Server actions (login/logout) get Next's
  built-in Origin check against cross-site requests.
- The API addresses runs only by ids the registry produced — a request is never
  joined onto a filesystem path.
- `X-Frame-Options: DENY`, `nosniff`, `no-referrer`; Next telemetry disabled by
  `run.sh`; no external fonts or CDNs.

## Manifests

The registry derives what it can from the folders — trajectory file and format,
original scripts (`pipelines/` and its sub-folders), every `skrubify*/` folder,
every `runtime_stats_*.json` (matched to the folder it measured, with how many
entries are stale) — so a new skrubify folder or runtime store appears without
editing anything. Two small files record the rest:

`<dataset>/dataset.toml`

```toml
label = "NYC taxi fare"
task = "regression"
data = "local"                 # default; or a url, e.g. "gs://bucket/lake"
note = "..."

[metric]                       # MLE-STAR and mlevolve do not record its name
name = "rmse"
lower_is_better = true

[defaults]                     # for runs with several sources / runtime stores
source = "skrubify_5_6_sol"    # preferred skrubify folder, where a run has it
runtime = "full"               # "full" | "sample": which kind of store to prefer
```

`<dataset>/<run>/run.toml`

```toml
agent = "mle-star"             # mle-star | mlevolve | mle-claude   (required)
kind = "agent"                 # default; "derived" for copies/controlled reruns
# derived_from = "dataset/run" # required for kind = "derived"; canonical id
# aliases = ["old_run_name"]   # previous folder names in this dataset
# representation = "rewrite" # default "original"; explain provenance in note
# lineage_note = "..."        # explain missing lineage when none was retained
label = "MLE-STAR run 1"
note = "shown on the run page"
# variant = "greedy"                       # default: meta-mle's workspace.json policy; the dashboard
                                           # treats "<agent> · <variant>" as its own agent
# trajectory = "final_state.json"          # default: detected
# originals = ["pipelines/1"]              # default: pipelines/ + sub-folders with .py

# [metric] overrides the dataset's

[sources.skrubify_openai]      # annotate a skrubify folder (key = folder name)
label = "OpenAI translation"
default = true                 # the source analyses use by default
fold_identical_code = true     # pipeline_analyzer --fold-identical-code
# dirs = ["skrubify_openai"]   # default: the folder + sub-folders with .py
# hidden = true
note = "..."

[runtime.runtime_stats_skrubify_openai_fulldata]   # annotate a store (key = file stem)
label = "full data"
default = true
# hidden = true
note = "..."
```

`<dataset>/<run>/test_scores.toml` (optional): the score on the secret test set

The agents only ever see their own validation score; this file adds the
held-out one, scored outside the agent's loop. It holds **scores only**: the
true test labels never enter the repo (keep them outside the repo tree
entirely, e.g. `~/private_labels/<dataset>/`, so no agent run from this
checkout can read them, and no `input/` or sample folder carries them).

```toml
scored_at = 2026-10-03
note = "Kaggle private leaderboard"
# metric = "rmse"              # only if not the run's metric; then no val/test gap is shown

[final]                        # the submission the agent handed in
score = 0.9573
pipeline = "final_solution"    # the step that produced it: a module name from the Steps table
file = "pipelines/ensemble/final/submission.csv"   # the predictions scored

[steps]                        # optional: where the run kept predictions per step
pipeline_12 = 0.9561
```

The corpus table gets a **Test** column next to **Best val**, the run page a
**test** fact and, when steps are scored, a **Test** column in the Steps table;
the small number beside a test score is test − validation of the same step
(+ = test better). The submitted step is badged in the Steps table. Step names
not in the lineage are reported as warnings.

### Which source and runtime store a view uses

The operator explorer and operator statistics depend on the **skrub source**,
the runtime profile on the **runtime store**. Both are picked on the run page
(kept in the URL, `?source=&runtime=`, so a view can be linked), and resolved
in this order — the page says which rule applied:

1. the page's explicit choice,
2. the only one there is,
3. `default = true` in `run.toml`,
4. `[defaults]` in `dataset.toml`,
5. built in: the source covering the most pipelines (the agent's own plans on a
   tie); the store measuring the selected source, full data before sampled,
   then the most pipelines measured.

For mle-claude runs the agent's own `pipelines/` are the skrub plans and
`pipelines/results.json` is the lineage; its entries (not a file pattern) define
which files are pipelines, so shared modules and `data_exploration_*.py` are
left out.

Check the manifests and see what the site will show, without starting it:

```bash
uv run python -m website.backend.registry                 # one line per run + warnings
uv run python -m website.backend.registry --run ttt-task/mlevolve_run_2
PYTHONPATH=tools python -m website.backend.check_corpus --check-tracked
```

The corpus header counts independent agent runs separately from derived copies.
Derived copies remain in the corpus table with a badge and an origin link on the
run page; their inherited lineage scores are not new validation results. They are
excluded from the cross-run dashboard. The registry CLI, API and README count
the same 56 agent runs and 1,986 pipelines. Historical run aliases resolve in the
API and redirect to the canonical website URL, preserving query parameters.

The publication check and its regression tests require only the standard library
(`PYTHONPATH=tools python -m unittest discover -s website/tests -v`). CI checks
that required study records are actually tracked, so a local ignored results file
cannot silently repair an otherwise incomplete checkout.

## Code analysis

The run page's **Code** section reads the agent's original scripts with
`tools/code_stats` (see its README) — no import, no data, no skrub plans — so
it is there for every MLE-STAR and mlevolve run, including the ones nobody has
skrubified yet: size and structure, the models / transformers / CV splitters /
metrics used (with how many pipelines use each and which used it first),
libraries, files read, pandas vs polars, run-time `pip install`s, and a
per-pipeline table whose rows open the components with their hyperparameters.
**Change along the trajectory** shows the CDF of the ratio of changed code
lines over every parent → child step (median, p90, p99 marked), and charts
lines changed against the parent
(added + removed) and lines of code per step, in trajectory order, with the
median change, median similarity and how many steps repeat their parent's
code. The steps table gets **lines changed**, **changed** (the ratio) and **code
vs parent** columns (components added/removed, hyperparameters changed; the full
comparison in the tooltip). Files read are grouped under their folder, so a
data lake's prefix shows once.

What a script imports from its run's own modules (mle-claude's `common.py`,
`features.py`, `nn.py`, ...) is inlined before measuring (`code_stats.inline`),
each reached definition once, so a five-line skrub plan over shared helpers is
measured with the code it uses (`*` on its line count). The shared modules exist
in one version only: an edit to `common.py` mid-run is not visible as a step change.

It runs inside the API, cached per file (path, size, mtime, and those of the
run's other files); the API parses every run once in a background thread at
start (~50 s for the corpus).

## Global dashboard

`/dashboard` (`/api/dashboard`, `run_dashboard` in `code_analysis.py`) puts every
run's code analysis side by side, filterable by dataset and agent: change ratio
CDFs, change and size along the normalised trajectory, a component heatmap
(models, model library, validation, metrics, imports × dataset / agent / run),
breadth of the search, script size per run, and a sortable runs table.

## Operator analysis: background builds and cache

Extracting operator DAGs imports every pipeline (skrub, stratum, torch, the
run's own modules), so it runs in `backend/worker.py`, never in the API. Opening
a run page starts the build for the selected source; the page polls and shows
the explorer when it is ready (5 s for the 68-pipeline dec21 MLE-STAR run, 13 s
for the nyc data-lake run). At most two builds run at once; more are queued.

Results are cached in `website/.cache/analysis/<dataset>/<run>/<source>-<key>.json`
(gitignored). The key hashes every `.py` file in the source's folders, the
lineage file, the stratum build and the analyzer's own code, so editing a
pipeline, re-pinning stratum or changing the analyzer rebuilds automatically;
nothing needs invalidating by hand. A failed build shows its log and a retry
button.

The worker turns off skrub's per-DataOp creation-stack recording (only used
for "defined here" in error messages): it was ~80% of plan-building time, and
the extracted DAGs are byte-identical without it.

## Operator explorer: grouping

Before layout, every connected region of operations carried by the same ticked
pipelines collapses into one stacked box ("12 operations · Numeric ×4 ·
Drop ×2"), recomputed on every selection change. Click a box to expand it;
click one of its operations to collapse it again from the inspector; "expand
all" / "collapse all"; "group" turns it off. Estimators stay visible and split
the regions around them unless "estimators too" is ticked. On the nyc run, all
32 pipelines' 1364 operations draw as 131 boxes.

The collapsed graph is always acyclic. An operation's inputs belong to every
pipeline the operation belongs to, so pipeline sets only shrink along a path,
and a path leaving a region and re-entering it can only pass through operations
of that same region. Estimators kept visible would break this, so regions are
also cut at each estimator (keyed by the estimators upstream of them).
`contract()` in `components/explorer/engine.js` is the pure core. It throws
rather than drawing a cycle, and was property-tested on the cached analyses:
2242 random selections, diff pairs and expand states, with no cycle, no mixed
pipeline set and no disconnected group.

## Actions

The run page's **Actions** section starts long-running jobs. Each job runs
detached (it survives an API reload) with its state in
`website/.cache/actions/<id>/` (spec, log, pid, exit); the page polls it, shows
progress and log, and re-renders when it ends. **stop** takes down the whole
process tree. The frontend sends parameters only; `backend/actions.py` builds
and validates every command from the registry.

The **Jobs** page (top bar, or the job count on the corpus page) lists every
job on the node, newest first, filterable by state and action, with progress,
duration, a stop button and the log one click away.

### Build sample

Builds `<dataset>/sample_<size>/` with `tools/dataset_sample`, from the
`[sample]` recipe in `dataset.toml` (see `tools/dataset_sample/README.md`):
same file names as `input/`, fewer rows, joins and classes kept intact, a
`sample_manifest.json` beside it. It is built in a hidden folder and moved into
place only after its checks pass; "rebuild" replaces an existing one. Greyed
out, with the reason, where the dataset has no recipe or no local `input/`.
One build per dataset at a time, and never over a sample a sweep is reading.

Recognised data folders: `<dataset>/input/` is the full data, and every other
non-hidden sub-folder with its own `input/` is a sample (usable as `--run-in`).

### Runtime sweep

Runs `pipeline_analyzer.runtime` over one skrub source on the full data or a
sample folder, with a timeout per pipeline, retry failed and re-measure all.
It writes the store that already holds this source on this data — the tool
treats it as a cache: fresh entries are kept, missing and stale ones (other
code, other stratum build, a sample rebuilt differently) re-measured — or
creates `runtime_stats_<source>_<sample folder | fulldata>.json`. "check what
would run" shows the tool's own `--list` (~12 s: it imports stratum for the
build). Only one sweep runs at a time on the node, because two side by side
would skew each other's timings. A sweep that finished with some failed
pipelines is *done* (the failures are counted); *failed* means the tool itself
crashed.

## Adding an analysis or action

1. For an action, declare it in `frontend/lib/capabilities.ts` with its
   requirement (lineage, skrub plans, runtime store, data, ...) — the run page
   shows it greyed out with the reason where the run cannot support it. An
   analysis section states its own reason when its input is missing.
2. Add the backend endpoint in `backend/app.py`; anything that imports skrub,
   stratum or a pipeline belongs in a worker process, not in the API process.
   A long-running action builds its command in `backend/actions.py` from the
   registry run and validated parameters (never a path or command from the
   request), and starts it with `actions._start(spec)`.
3. Add the page or component under `frontend/app/(main)/`. Mutations are
   server actions (`frontend/app/actions/run-actions.ts`), which get Next's
   Origin check.

## Status

Done: registry and manifests, API, login, corpus page, run page — source and
runtime-store pickers, search tree, operator explorer, operator statistics
(logical, physical), runtime profile, sources and coverage, runtime stores
(with a quiet hint when measured under an older stratum build), trajectory
metadata, steps with Δ vs parent, held-out test scores, code analysis, actions (build sample, runtime sweep).

Left out on purpose: the static report's per-step diff sections (the
explorer's "diff vs parent" colouring covers one step on demand).

Global views across runs are available on the dashboard. Derived experiments are
kept out of independent-agent comparisons; further actions can follow the same
capability and worker pattern.
