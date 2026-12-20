"""Strict RAM-cap helpers (`eda_helpers/memory.py`), streaming
enforcement in the shard scanners/loaders, and the zero-side-effect
import guarantee for `eda_helpers`."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

try:
    from .helpers import EDA_DIR, EDA_HELPERS_INIT, _write_synthetic_stage_shards, eda
except ImportError:  # imported as a top-level module (e.g. run as a script)
    from helpers import EDA_DIR, EDA_HELPERS_INIT, _write_synthetic_stage_shards, eda


class TestMemoryCap(unittest.TestCase):
    """Strict RAM-cap helpers (`eda_helpers/memory.py`) and streaming enforcement."""

    def setUp(self):
        self._saved_env = os.environ.pop("EDA_MAX_RAM_MB", None)
        self._saved_cap = eda.memory._active_cap_mb
        eda.memory._active_cap_mb = None  # isolate from configure_memory_cap in other tests

    def tearDown(self):
        eda.memory._active_cap_mb = self._saved_cap
        if self._saved_env is None:
            os.environ.pop("EDA_MAX_RAM_MB", None)
        else:
            os.environ["EDA_MAX_RAM_MB"] = self._saved_env

    def test_memory_budget_exceeded_is_memory_error(self):
        self.assertTrue(issubclass(eda.memory.MemoryBudgetExceeded, MemoryError))

    def test_get_active_ram_cap_mb_env_override_and_validation(self):
        self.assertEqual(eda.memory.get_active_ram_cap_mb(), eda.memory.DEFAULT_MAX_RAM_MB)
        os.environ["EDA_MAX_RAM_MB"] = "2048"
        self.assertEqual(eda.memory.get_active_ram_cap_mb(), 2048)
        self.assertEqual(eda.memory.get_active_ram_cap_mb(512), 512)  # explicit arg wins
        for bad in ("0", "-5", "not-a-number"):
            os.environ["EDA_MAX_RAM_MB"] = bad
            with self.assertRaises(ValueError):
                eda.memory.get_active_ram_cap_mb()
        with self.assertRaises(ValueError):
            eda.memory.get_active_ram_cap_mb(0)

    def test_get_process_rss_mb_positive_and_plausible(self):
        rss = eda.memory.get_process_rss_mb()
        self.assertGreater(rss, 0.0)
        self.assertLess(rss, 64 * 1024)  # a pytest process stays far below 64 GiB

    def test_configure_memory_cap_caps_pyarrow_threads_and_returns_cap(self):
        import pyarrow as pa

        cap = eda.memory.configure_memory_cap(1536)
        self.assertEqual(cap, 1536)
        self.assertEqual(eda.memory.get_active_ram_cap_mb(), 1536)
        self.assertLessEqual(pa.cpu_count(), 2)
        self.assertLessEqual(pa.io_thread_count(), 2)

    def test_configure_memory_cap_reads_env_when_no_arg(self):
        os.environ["EDA_MAX_RAM_MB"] = "1024"
        self.assertEqual(eda.memory.configure_memory_cap(), 1024)

    def test_release_buffers_returns_trim_result_and_releases_pyarrow_pool(self):
        import types
        from unittest import mock

        self.assertIn(eda.memory.release_buffers(), (0, 1))

        released = []

        class _FakePool:
            def release_unused(self):
                released.append(True)

        fake_pyarrow = types.SimpleNamespace(default_memory_pool=_FakePool)
        fake_libc = types.SimpleNamespace(malloc_trim=lambda _pad: 1)
        with mock.patch.dict(sys.modules, {"pyarrow": fake_pyarrow}):
            with mock.patch.object(eda.memory, "_get_libc", return_value=fake_libc):
                self.assertEqual(eda.memory.release_buffers(), 1)
        self.assertEqual(released, [True])

        with mock.patch.dict(sys.modules, {"pyarrow": fake_pyarrow}):
            with mock.patch.object(eda.memory, "_get_libc", return_value=None):
                self.assertEqual(eda.memory.release_buffers(), 0)
        self.assertEqual(released, [True, True])

    def test_release_buffers_swallows_pool_and_libc_errors(self):
        import types
        from unittest import mock

        def _boom(*_args, **_kwargs):
            raise RuntimeError("boom")

        class _BadPool:
            release_unused = staticmethod(_boom)

        fake_pyarrow = types.SimpleNamespace(default_memory_pool=_BadPool)
        fake_libc = types.SimpleNamespace(malloc_trim=_boom)
        with mock.patch.dict(sys.modules, {"pyarrow": fake_pyarrow}):
            with mock.patch.object(eda.memory, "_get_libc", return_value=fake_libc):
                self.assertEqual(eda.memory.release_buffers(), 0)

    def test_check_ram_budget_raises_when_cap_below_live_rss(self):
        rss = eda.memory.get_process_rss_mb()
        with self.assertRaises(eda.memory.MemoryBudgetExceeded):
            eda.memory.check_ram_budget(max_ram_mb=max(1, int(rss) // 2), context="unit test")
        # Generous cap must never raise and must return the live RSS.
        self.assertGreater(eda.memory.check_ram_budget(max_ram_mb=max(64, int(rss * 10))), 0.0)

    def test_scan_stage_shards_skips_duplicate_copies_instead_of_summing(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            _write_synthetic_stage_shards(data_dir)
            df = eda.scan_stage_shards(data_dir, "step5")
            by_repo = df.set_index("repo_stem")
            # gamma canonical shard holds 1 pair / 1 instance; the ` (1)` Drive
            # copy must be ignored, never summed onto the canonical counts.
            self.assertEqual(int(by_repo.at["gamma", "pairs"]), 1)
            self.assertEqual(int(by_repo.at["gamma", "distinct_instances"]), 1)

    def test_scan_stage_shards_falls_back_to_one_duplicate_when_canonical_missing(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            _write_synthetic_stage_shards(data_dir)
            (data_dir / "step5_output" / "gamma-pairs.parquet").unlink()
            df = eda.scan_stage_shards(data_dir, "step5")
            by_repo = df.set_index("repo_stem")
            self.assertEqual(int(by_repo.at["gamma", "pairs"]), 1)
            self.assertEqual(int(by_repo.at["gamma", "distinct_instances"]), 1)

    def test_load_stage_data_raises_memory_budget_exceeded_with_tiny_cap(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            _write_synthetic_stage_shards(data_dir)
            for stage in ("step5", "step6", "step7"):
                with self.assertRaises(eda.memory.MemoryBudgetExceeded):
                    eda.load_stage_data(data_dir, stage, max_ram_mb=1)

    def test_load_stage_data_honors_env_cap_when_arg_missing(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            _write_synthetic_stage_shards(data_dir)
            os.environ["EDA_MAX_RAM_MB"] = "1"
            try:
                with self.assertRaises(eda.memory.MemoryBudgetExceeded):
                    eda.load_stage_data(data_dir, "step6")
            finally:
                os.environ.pop("EDA_MAX_RAM_MB", None)


class TestZeroSideEffectImport(unittest.TestCase):
    def test_import_has_no_io_and_no_colab(self):
        import subprocess, tempfile, os
        with tempfile.TemporaryDirectory() as td:
            probe = (
                "import sys, json, os;"
                "os.chdir(%r);"
                "sys.path.insert(0, %r);"
                "import eda_helpers;"
                "print(json.dumps({"
                "'colab': any(k.startswith('google.colab') for k in sys.modules),"
                "'matplotlib': 'matplotlib' in sys.modules}))"
                % (td, str(EDA_DIR))
            )
            r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn('"colab": false', r.stdout)
            self.assertIn('"matplotlib": false', r.stdout)
            self.assertFalse((Path(td) / "eda_cache").exists())
            self.assertTrue(EDA_HELPERS_INIT.exists())

    def test_driver_import_exports_runner_with_no_side_effects(self):
        import subprocess
        with tempfile.TemporaryDirectory() as td:
            fresh_data = Path(td) / "fresh_data"
            fresh_data.mkdir()
            probe = (
                "import sys, json, os;"
                "os.environ['DS_DATA_DIR'] = %r;"
                "os.chdir(%r);"
                "sys.path.insert(0, %r);"
                "import eda_helpers as eda;"
                "import eda_helpers.driver as driver;"
                "print(json.dumps({"
                "'colab': any(k.startswith('google.colab') for k in sys.modules),"
                "'matplotlib': 'matplotlib' in sys.modules,"
                "'run_notebook': eda._RUN_NOTEBOOK,"
                "'runner_callable': callable(eda.run_all_stages),"
                "'flag_shared': eda._RUN_NOTEBOOK is driver._RUN_NOTEBOOK,"
                "'cache_created': os.path.exists("
                "os.path.join(os.environ['DS_DATA_DIR'], 'eda_cache'))}))"
                % (str(fresh_data), td, str(EDA_DIR))
            )
            r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn('"colab": false', r.stdout)
            self.assertIn('"matplotlib": false', r.stdout)
            self.assertIn('"run_notebook": false', r.stdout)
            self.assertIn('"runner_callable": true', r.stdout)
            self.assertIn('"flag_shared": true', r.stdout)
            self.assertIn('"cache_created": false', r.stdout)
            self.assertFalse((fresh_data / "eda_cache").exists())


if __name__ == "__main__":
    unittest.main()
