"""Check published corpus records without importing pipelines or downloading data.

    PYTHONPATH=tools python -m website.backend.check_corpus --check-tracked

Only the standard library is needed. Historical runtime measurements, missing
local datasets, partial rewrites, and explicitly documented missing lineage are
reported as context rather than treated as corrupt study records.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

from .registry import REPO_ROOT, SKRUB_PLAN_AGENTS, corpus_counts, load_corpus


def audit(root: Path, tracked: set[str] | None = None) -> dict:
    root = root.resolve()
    corpus = load_corpus(root)
    errors, notes = [], []
    workspace_ids: dict[str, str] = {}

    def require(path: Path) -> None:
        rel = str(path.relative_to(root))
        if not path.is_file():
            errors.append(f"{rel}: required study record is missing")
        elif tracked is not None and rel not in tracked:
            errors.append(f"{rel}: study record is not tracked by Git")

    def read_object(path: Path) -> dict:
        require(path)
        if not path.is_file():
            return {}
        try:
            obj = json.loads(path.read_text())
            if not isinstance(obj, dict):
                raise ValueError("expected a JSON object")
            return obj
        except (ValueError, OSError) as exc:
            errors.append(f"{path.relative_to(root)}: {exc}")
            return {}

    for ds in corpus:
        require(ds.path / "dataset.toml")
        errors.extend(f"{ds.name}: {w}" for w in ds.warnings)
        for manifest in ds.path.glob("*/sample_manifest.json"):
            read_object(manifest)
        for run in ds.runs:
            require(run.path / "run.toml")
            errors.extend(f"{run.id}: {w}" for w in run.warnings)
            if not run.agent:
                errors.append(f"{run.id}: missing agent")
            if not run.metric.name or not isinstance(run.metric.lower_is_better, bool):
                errors.append(f"{run.id}: metric name and direction must be recorded")
            if run.lineage_note and not run.steps:
                notes.append(f"{run.id}: {run.lineage_note}")
            if run.agent in SKRUB_PLAN_AGENTS:
                require(run.path / "pipelines" / "results.json")
                workspace = read_object(run.path / "workspace.json")
                wid = workspace.get("id")
                if isinstance(wid, str) and run.kind == "agent":
                    if wid in workspace_ids:
                        errors.append(f"{run.id}: workspace id duplicates {workspace_ids[wid]}")
                    workspace_ids[wid] = run.id
            if run.agent == "meta-mle":
                if not run.variant:
                    errors.append(f"{run.id}: no search policy in workspace.json or variant in run.toml")
                graph = read_object(run.path / "graph.json")
                candidates = graph.get("candidates")
                if not isinstance(candidates, list) or any(not isinstance(c, dict) for c in candidates):
                    errors.append(f"{run.id}: graph candidates must be a list of objects")
                else:
                    ids = [c.get("id") for c in candidates]
                    if any(not isinstance(cid, str) for cid in ids):
                        errors.append(f"{run.id}: graph candidates need string ids")
                    elif len(set(ids)) != len(ids):
                        errors.append(f"{run.id}: duplicate graph candidate ids")
                    else:
                        known = set(ids)
                        for c in candidates:
                            for ref in c.get("reference_ids") or []:
                                if ref not in known:
                                    errors.append(f"{run.id}: graph reference {ref!r} has no candidate")
            if run.trajectory_file:
                require(run.trajectory_file)
            if run.test:
                require(run.path / "test_scores.toml")
            sources = [*run.sources, *([run.originals] if run.originals else [])]
            for path in {p for source in sources for p in source.files.values()}:
                require(path)
            for store in run.runtime:
                require(store.path)
                # Leaf-file hashes do not establish which shared helper version
                # was measured. Do not silently bless historical stores as fresh.
                notes.append(f"{run.id}/{store.path.name}: {store.n_ok} successful, "
                             f"{store.n_failed} failed historical measurements; "
                             f"stratum={','.join(store.commits)}")

    counts = corpus_counts(corpus)
    readme = root / "README.md"
    if readme.is_file():
        match = re.search(r"(\d+) dataset folders, (\d+) agent runs, \*\*(\d+) pipelines\*\*", readme.read_text())
        if match and tuple(map(int, match.groups())) != tuple(counts[k] for k in ("datasets", "agent_runs", "pipelines")):
            errors.append("README.md: corpus counts disagree with the registry")
    return {"counts": counts, "errors": sorted(set(errors)), "notes": sorted(set(notes))}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--check-tracked", action="store_true", help="require study records in the Git index")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    tracked = None
    if args.check_tracked:
        result = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, text=True)
        if result.returncode:
            parser.error("--check-tracked requires a Git checkout")
        tracked = set(result.stdout.split("\0"))
    result = audit(root, tracked)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        c = result["counts"]
        print(f"{c['datasets']} datasets, {c['agent_runs']} agent runs, "
              f"{c['derived_runs']} derived copies, {c['pipelines']} pipelines")
        for error in result["errors"]:
            print(f"ERROR: {error}")
        for note in result["notes"]:
            print(f"NOTE: {note}")
        print(f"Corpus check: {len(result['errors'])} error(s)")
    return int(bool(result["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
