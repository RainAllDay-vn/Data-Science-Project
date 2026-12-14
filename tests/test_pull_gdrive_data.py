import json
import subprocess  # noqa: F401  (used via monkeypatch assertions)
import unittest
from pathlib import Path

from scripts.pull_gdrive_data import (
    STAGES, STEP7_ROOT_FOLDER_ID, build_stage_commands, main, verify_downloads,
)

GI = 1024**3


def _cmd_str(argv):
    return " ".join(argv)


def _manifest(repo, size, instances=0, tasks=0):
    return {"repos": {repo: {"file_name": f"{repo}-filtered.parquet", "size_bytes": size,
                             "instances_count": instances, "task_count": tasks, "num_tasks": tasks}},
            "total_instances_filtered": 999999}  # stale top-level header, must be ignored


class TestCommandConstruction(unittest.TestCase):
    def test_step7_bare_gdrive_root_with_folder_id(self):
        cmds = build_stage_commands(["step7"], Path("data"))
        self.assertEqual(len(cmds), 1)
        c = _cmd_str(cmds[0])
        self.assertIn(f"--drive-root-folder-id={STEP7_ROOT_FOLDER_ID}", c)
        self.assertIn(" gdrive: ", c)          # bare source, no path after remote
        self.assertIn(str(Path("data/step7_output")), c)

    def test_step1_6_prefixes_and_fixed_eda_cache_prefix(self):
        cmds = build_stage_commands(STAGES, Path("data"), drive_root="Data Science/data")
        joined = "\n".join(_cmd_str(c) for c in cmds)
        self.assertIn("gdrive:Data Science/data/step5_output/", joined)
        self.assertIn("gdrive:Data Science/colab_outputs/eda_cache/", joined)

    def test_step3_copies_prs_and_tasks_only(self):
        srcs = [_cmd_str(c) for c in build_stage_commands(["step3"], Path("data"))]
        self.assertTrue(any("step3_output/prs/" in s for s in srcs))
        self.assertTrue(any("step3_output/tasks/" in s for s in srcs))
        self.assertFalse(any("data.zip" in s for s in srcs))

    def test_safe_copy_flags_and_step5_backup_exclusion(self):
        cmds = build_stage_commands(STAGES, Path("data"))
        for c in cmds:
            self.assertIn("--no-update-modtime", c)
            self.assertIn("--retries", c)
        step5 = _cmd_str(next(c for c in cmds if "step5_output" in _cmd_str(c)))
        self.assertIn("--exclude step5_output_backup/**", step5)

    def test_repos_filter_skips_whole_corpus_stages(self):
        cmds = build_stage_commands(
            ["step1", "step2", "step7"], Path("data"), repos=["alpha"],
            repo_files={"step7": ["alpha-filtered.parquet", "beta-filtered.parquet"]})
        step1 = _cmd_str(cmds[0])
        self.assertNotIn("alpha", step1)          # whole-corpus: untouched
        step7 = _cmd_str(cmds[2])
        self.assertIn("--include alpha-filtered.parquet", step7)
        self.assertNotIn("beta", step7)           # non-matching shard excluded

    def test_manifest_dual_copy_commands(self):
        joined = "\n".join(_cmd_str(c) for c in build_stage_commands(["manifests"], Path("data")))
        for name in ("step5_gdrive_manifest.json", "step6_gdrive_manifest.json",
                     "step7_gdrive_manifest.json", "manifest_summary_steps_5_6_7.json"):
            self.assertIn(f"data/eda_cache/manifests/{name}", joined)
        for name in ("step5_gdrive_manifest.json", "step6_gdrive_manifest.json",
                     "step7_gdrive_manifest.json"):
            self.assertIn(f"data/{name}", joined)          # pipeline_runner.py:56-58 paths
        # the summary has NO second copy at data/ root
        summary_only = [ln for ln in joined.splitlines() if "manifest_summary" in ln]
        self.assertTrue(summary_only)
        self.assertTrue(all("eda_cache/manifests" in ln for ln in summary_only))


class TestReposAndDryRun(unittest.TestCase):
    def test_unknown_stem_errors_with_closest_match(self):
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["--repos", "alpa", "--dry-run"])
        self.assertNotEqual(rc, 0)
        self.assertIn("alpha", buf.getvalue())    # closest match listed

    def test_dry_run_prints_without_executing(self):
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["--stages", "step5,step7", "--dry-run"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("rclone", out)
        self.assertIn("step7_output", out)


class TestVerifyOnly(unittest.TestCase):
    def _populated(self, root: Path, m7_bytes=100):
        (root / "step7_gdrive_manifest.json").write_text(json.dumps(_manifest("alpha", m7_bytes)))
        shard = root / "step7_output" / "alpha-filtered.parquet"
        shard.parent.mkdir(parents=True, exist_ok=True)
        shard.write_bytes(b"x" * m7_bytes)

    def test_passes_on_populated_fixture_ignoring_top_level_totals(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._populated(root)
            self.assertEqual(verify_downloads(root, ["step7"]), [])
            # corrupt the stale top-level header; result must not change
            m = json.loads((root / "step7_gdrive_manifest.json").read_text())
            m["total_instances_filtered"] = "not-a-number"
            (root / "step7_gdrive_manifest.json").write_text(json.dumps(m))
            self.assertEqual(verify_downloads(root, ["step7"]), [])

    def test_fails_on_missing_or_undersized_file(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._populated(root, m7_bytes=100)
            (root / "step7_output" / "alpha-filtered.parquet").write_bytes(b"x" * 10)
            problems = verify_downloads(root, ["step7"])
            self.assertEqual(len(problems), 1)
            self.assertIn("alpha", problems[0])

    def test_verify_only_cli_exit_codes(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._populated(root)
            self.assertEqual(main(["--stages", "step7", "--verify-only", "--data-dir", str(root)]), 0)
            (root / "step7_output" / "alpha-filtered.parquet").unlink()
            self.assertNotEqual(main(["--stages", "step7", "--verify-only", "--data-dir", str(root)]), 0)

    def test_remote_lsjson_comparison_with_injected_lister(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._populated(root, m7_bytes=100)
            fake = lambda source: [("alpha-filtered.parquet", 100)]        # matches
            self.assertEqual(verify_downloads(root, ["step7"], list_remote=fake), [])
            fake_bad = lambda source: [("alpha-filtered.parquet", 5)]      # mismatch
            self.assertNotEqual(verify_downloads(root, ["step7"], list_remote=fake_bad), [])


if __name__ == "__main__":
    unittest.main()
