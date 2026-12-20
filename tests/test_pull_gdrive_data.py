import json
import subprocess  # noqa: F401  (used via monkeypatch assertions)
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import scripts.pull_gdrive_data as pull_mod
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


class TestThroughputFlags(unittest.TestCase):
    def test_checkers_fast_list_size_only_applied_to_copy(self):
        cmds = build_stage_commands(["step1"], Path("data"), checkers=16, fast_list=True, size_only=True)
        self.assertEqual(len(cmds), 1)
        c = _cmd_str(cmds[0])
        self.assertIn("--checkers 16", c)
        self.assertIn("--fast-list", c)
        self.assertIn("--size-only", c)
        self.assertIn("--no-update-modtime", c)

    def test_new_flags_absent_by_default(self):
        for stage in ("step1", "step7"):
            c = _cmd_str(build_stage_commands([stage], Path("data"))[0])
            self.assertNotIn("--checkers", c)
            self.assertNotIn("--fast-list", c)
            self.assertNotIn("--size-only", c)

    def test_fast_list_not_added_to_copyto(self):
        cmds = build_stage_commands(["manifests"], Path("data"), checkers=8, fast_list=True, size_only=True)
        self.assertTrue(cmds)
        for cmd in cmds:
            self.assertEqual(cmd[1], "copyto")
            s = _cmd_str(cmd)
            self.assertIn("--checkers 8", s)
            self.assertIn("--size-only", s)
            self.assertNotIn("--fast-list", s)

    def test_cli_passes_throughput_flags_to_dry_run(self):
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["--stages", "step1,manifests", "--dry-run",
                       "--checkers", "16", "--fast-list", "--size-only"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("--checkers 16", out)
        self.assertIn("--size-only", out)
        copy_lines = [ln for ln in out.splitlines() if " copy " in ln]
        self.assertTrue(copy_lines)
        self.assertTrue(all("--fast-list" in ln for ln in copy_lines))
        copyto_lines = [ln for ln in out.splitlines() if " copyto " in ln]
        self.assertTrue(copyto_lines)
        self.assertTrue(all("--fast-list" not in ln for ln in copyto_lines))

    def test_dry_run_accepts_full_throughput_command(self):
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["--dry-run", "--jobs", "4", "--transfers", "8",
                       "--checkers", "16", "--fast-list", "--size-only"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("step7_output", out)
        self.assertIn("--checkers 16", out)
        self.assertIn("--fast-list", out)
        self.assertIn("--size-only", out)


class TestParallelJobs(unittest.TestCase):
    def _run_with_fake_rclone(self, argv, command_delay=0.3):
        lock = threading.Lock()
        state = {"active": 0, "peak": 0, "commands": []}

        def fake_run(command, check=True, **_kwargs):
            with lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
                state["commands"].append(list(command))
            time.sleep(command_delay)
            with lock:
                state["active"] -= 1
            return subprocess.CompletedProcess(command, 0)

        with mock.patch.object(pull_mod.subprocess, "run", side_effect=fake_run), \
                mock.patch.object(pull_mod, "_rclone_lsjson", return_value=[]):
            rc = main(argv)
        return rc, state["peak"], state["commands"]

    def test_default_jobs_run_sequentially(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            rc, peak, executed = self._run_with_fake_rclone(["--stages", "step1,step2", "--data-dir", td])
            self.assertEqual(rc, 0)
            self.assertEqual(peak, 1)
            copies = [c for c in executed if c[1] == "copy"]
            self.assertEqual(len(copies), 2)

    def test_jobs_four_runs_stage_copies_concurrently(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            rc, peak, executed = self._run_with_fake_rclone(
                ["--stages", "step1,step2,step4", "--data-dir", td, "--jobs", "4"])
            self.assertEqual(rc, 0)
            copies = [c for c in executed if c[1] == "copy"]
            self.assertEqual(len(copies), 3)
            self.assertGreaterEqual(peak, 2)

    def test_jobs_two_serializes_manifest_copytos_after_eda_cache_copy(self):
        import tempfile
        lock = threading.Lock()
        intervals: dict[str, tuple[float, float]] = {}

        def fake_run(command, check=True, **_kwargs):
            token = " ".join(command)
            with lock:
                start = time.monotonic()
            time.sleep(0.25)
            with lock:
                intervals[token] = (start, time.monotonic())
            return subprocess.CompletedProcess(command, 0)

        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(pull_mod.subprocess, "run", side_effect=fake_run), \
                    mock.patch.object(pull_mod, "_rclone_lsjson", return_value=[]):
                rc = main(["--stages", "eda_cache,manifests", "--data-dir", td, "--jobs", "2"])
        self.assertEqual(rc, 0)
        eda = [iv for tok, iv in intervals.items()
               if " copy gdrive:Data Science/colab_outputs/eda_cache/" in tok]
        copytos = [iv for tok, iv in intervals.items() if " copyto " in tok]
        self.assertEqual(len(eda), 1)
        self.assertEqual(len(copytos), 7)
        eda_end = eda[0][1]
        for start, _end in copytos:
            self.assertGreaterEqual(start, eda_end)

    def test_jobs_two_returns_nonzero_when_a_stage_copy_fails(self):
        import tempfile

        def fake_run(command, check=True, **_kwargs):
            if "step2_output" in " ".join(command):
                raise subprocess.CalledProcessError(1, command)
            return subprocess.CompletedProcess(command, 0)

        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(pull_mod.subprocess, "run", side_effect=fake_run), \
                    mock.patch.object(pull_mod, "_rclone_lsjson", return_value=[]):
                rc = main(["--stages", "step1,step2", "--data-dir", td, "--jobs", "2"])
        self.assertNotEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
