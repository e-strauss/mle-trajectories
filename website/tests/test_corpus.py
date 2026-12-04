"""Publication and migration regressions; no ML libraries or datasets needed."""
import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from website.backend.check_corpus import audit
from website.backend.registry import corpus_counts, find_run, load_corpus


class CorpusTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.write("dataset/dataset.toml", '[metric]\nname = "accuracy"\nlower_is_better = false\n')

    def write(self, rel, content):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return path

    def json(self, rel, content):
        return self.write(rel, json.dumps(content))

    def run_fixture(self, name="run", extra="", agent="mle-claude"):
        prefix = f"dataset/{name}"
        self.write(f"{prefix}/run.toml", f'agent = "{agent}"\n{extra}')
        self.write(f"{prefix}/pipelines/one.py", "raise RuntimeError('must never import a pipeline')\n")
        self.write(f"{prefix}/pipelines/two.py", "raise RuntimeError('also never imported')\n")
        self.write(f"{prefix}/pipelines/common.py", "# helper, not a scored pipeline\n")
        self.json(f"{prefix}/pipelines/results.json", [
            {"pipeline": "one", "parent": None, "metric": "accuracy", "score": 0.6},
            {"pipeline": "two", "parent": "one", "metric": "accuracy", "score": 0.7},
        ])
        self.json(f"{prefix}/workspace.json", {"id": name, "policy": "draft-greedy"})
        return self.root / prefix

    def test_counts_exclude_derived_and_support_modules(self):
        self.run_fixture()
        self.run_fixture("copy", 'kind = "derived"\nderived_from = "dataset/run"\n')
        c = corpus_counts(load_corpus(self.root))
        self.assertEqual(c, dict(datasets=1, agent_runs=1, derived_runs=1, pipelines=2, steps=2))
        self.assertEqual(audit(self.root)["errors"], [])

    def test_alias_resolves_without_an_extra_run(self):
        self.run_fixture(extra='aliases = ["old_v2"]\nrepresentation = "rewrite"\n')
        corpus = load_corpus(self.root)
        self.assertIs(find_run(corpus, "dataset/old_v2"), find_run(corpus, "dataset/run"))
        self.assertEqual(find_run(corpus, "dataset/old_v2").originals.label, "rewritten plans")
        self.assertIsNone(find_run(corpus, "other/old_v2"))
        self.assertEqual(corpus_counts(corpus)["agent_runs"], 1)

    def test_alias_collision_and_derived_cycles_are_errors(self):
        self.run_fixture(extra='aliases = ["copy"]\nkind = "derived"\nderived_from = "dataset/copy"\n')
        self.run_fixture("copy", 'kind = "derived"\nderived_from = "dataset/run"\n')
        errors = "\n".join(audit(self.root)["errors"])
        self.assertIn("ambiguous run name", errors)
        self.assertIn("cycle in run ancestry", errors)

    def test_missing_derived_parent_is_an_error(self):
        self.run_fixture(extra='kind = "derived"\nderived_from = "dataset/missing"\n')
        self.assertIn("no canonical run", "\n".join(audit(self.root)["errors"]))

    def test_ignored_records_fail_publication_check(self):
        run = self.run_fixture()
        tracked = {str(p.relative_to(self.root)) for p in self.root.rglob("*") if p.is_file()}
        tracked.remove("dataset/run/pipelines/results.json")
        self.assertIn("dataset/run/pipelines/results.json: study record is not tracked by Git",
                      audit(self.root, tracked)["errors"])
        (run / "workspace.json").unlink()
        self.assertIn("dataset/run/workspace.json: required study record is missing",
                      audit(self.root)["errors"])

    def test_missing_original_is_an_error(self):
        run = self.run_fixture()
        (run / "pipelines/two.py").unlink()
        self.assertIn("have no original file", "\n".join(audit(self.root)["errors"]))

    def test_bad_lineage_is_an_error(self):
        self.run_fixture()
        cases = [
            ([{"pipeline": "one", "parent": "missing"}], "unknown parent"),
            ([{"pipeline": "one", "parent": "two"}, {"pipeline": "two", "parent": "one"}], "parent cycle"),
            ([{"pipeline": "one"}, {"pipeline": "one"}], "duplicate pipeline names"),
            ([{"pipeline": "one", "metric": "accuracy"}, {"pipeline": "two", "metric": "f1"}], "multiple validation metrics"),
        ]
        for rows, message in cases:
            with self.subTest(message=message):
                self.json("dataset/run/pipelines/results.json", rows)
                self.assertIn(message, "\n".join(audit(self.root)["errors"]))

    def test_missing_lineage_requires_an_explanation(self):
        self.write("dataset/run/run.toml", 'agent = "mle-star"\n')
        self.write("dataset/run/pipelines/one.py", "# original\n")
        self.assertIn("no lineage", "\n".join(audit(self.root)["errors"]))
        self.write("dataset/run/run.toml", 'agent = "mle-star"\nlineage_note = "No state retained after agent error."\n')
        result = audit(self.root)
        self.assertEqual(result["errors"], [])
        self.assertIn("No state retained", result["notes"][0])

    def test_graph_records_restore_cross_branch_refs_and_search_profile(self):
        run = self.run_fixture(agent="meta-mle")
        self.json("dataset/run/pipelines/results.json", [
            {"pipeline": "one", "metric": "accuracy"}, {"pipeline": "two", "metric": "accuracy"},
        ])
        candidates = [{"id": name, "source_sha256": hashlib.sha256((run / f"pipelines/{name}.py").read_bytes()).hexdigest(),
                       "reference_ids": ["one"] if name == "two" else []} for name in ("one", "two")]
        self.json("dataset/run/graph.json", {"candidates": candidates})
        record = find_run(load_corpus(self.root), "dataset/run")
        self.assertEqual(record.variant, "greedy")
        self.assertEqual(record.steps[1].refs, ("one",))
        self.assertEqual(audit(self.root)["errors"], [])
        candidates[1]["reference_ids"] = ["missing"]
        self.json("dataset/run/graph.json", {"candidates": candidates})
        self.assertIn("has no candidate", "\n".join(audit(self.root)["errors"]))

    def test_sample_measurements_keep_identity_without_ignored_data(self):
        run = self.run_fixture()
        self.json("dataset/sample_10/sample_manifest.json", {"size": 10})
        self.json("dataset/run/runtime_stats_pipelines.json", {
            "meta": {"pipelines": ["/old/machine/dataset/old_v2/pipelines"],
                     "run_in": "/old/machine/dataset/sample_10"}, "pipelines": {},
        })
        record = find_run(load_corpus(self.root), "dataset/run")
        self.assertEqual(record.dataset.samples, [])
        self.assertEqual(record.runtime[0].data, "sample_10")
        self.assertFalse(record.runtime[0].full_data)
        self.assertEqual(record.runtime[0].source, "pipelines")
        self.assertEqual(audit(self.root)["errors"], [])

    def test_readme_counts_are_checked(self):
        self.run_fixture()
        self.write("README.md", "1 dataset folders, 2 agent runs, **2 pipelines**\n")
        self.assertIn("README.md: corpus counts disagree with the registry", audit(self.root)["errors"])

    def test_publication_exceptions_do_not_admit_data_or_recovery_files(self):
        self.write(".gitignore", (Path(__file__).resolve().parents[2] / ".gitignore").read_text())
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        excluded = ["dataset/input/workspace.json", "dataset/sample/input/results.json",
                    ".local-archives/old/workspace.json", "website/frontend/.env.local"]
        included = ["dataset/run/workspace.json", "dataset/run/graph.json",
                    "dataset/run/pipelines/results.json"]
        for path in excluded + included:
            self.write(path, "{}")
        result = subprocess.run(["git", "-C", str(self.root), "-c", "core.excludesfile=/dev/null",
                                 "check-ignore", "--no-index", "--stdin"],
                                input="\n".join(excluded + included), text=True, capture_output=True, check=True)
        self.assertEqual(set(result.stdout.splitlines()), set(excluded))


if __name__ == "__main__":
    unittest.main()
