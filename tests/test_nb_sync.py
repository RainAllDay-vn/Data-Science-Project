"""Unit tests for Colab notebook sync, watcher, and rclone CLI."""

import base64
import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from notebooks.nb_sync import (
    list_remote_notebooks,
    load_state,
    main,
    notebook_to_py,
    pull_notebook,
    push_notebook,
    py_to_notebook,
    render_outputs_md,
    run_notebook,
    sync_notebook_pair,
    watch_directory,
)


def _sample_notebook() -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"provenance": [], "name": "demo.ipynb"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
        },
        "cells": [
            {
                "id": "md-1",
                "cell_type": "markdown",
                "metadata": {"id": "md-1"},
                "source": ["# Title\n", "\n", "Body"],
            },
            {
                "id": "code-1",
                "cell_type": "code",
                "metadata": {"id": "code-1", "cellView": "form"},
                "execution_count": 3,
                "outputs": [
                    {"output_type": "stream", "name": "stdout", "text": ["untouched ok\n"]}
                ],
                "source": ["x = 1  # @param {type:'integer'}\n", "print(x)"],
            },
            {
                "id": "code-2",
                "cell_type": "code",
                "metadata": {"id": "code-2"},
                "execution_count": 4,
                "outputs": [
                    {"output_type": "execute_result", "execution_count": 4, "data": {"text/plain": ["2"]}, "metadata": {}}
                ],
                "source": ["y = x + 1\n", "y"],
            },
        ],
    }


class TestNotebookCodec(unittest.TestCase):
    def test_roundtrip_preserves_metadata_outputs_and_markdown_headings(self) -> None:
        orig_nb = _sample_notebook()
        py_text = notebook_to_py(orig_nb)
        edited_py = py_text.replace("y = x + 1", "y = x + 10")

        updated = py_to_notebook(edited_py, base_nb=copy.deepcopy(orig_nb))

        self.assertEqual(updated["metadata"]["colab"], orig_nb["metadata"]["colab"])
        self.assertEqual("".join(updated["cells"][0]["source"]), "# Title\n\nBody")

        untouched = updated["cells"][1]
        self.assertEqual(untouched["id"], "code-1")
        self.assertEqual(untouched["execution_count"], 3)
        self.assertEqual(untouched["outputs"], orig_nb["cells"][1]["outputs"])
        self.assertEqual(untouched["metadata"], orig_nb["cells"][1]["metadata"])

        edited = updated["cells"][2]
        self.assertEqual(edited["id"], "code-2")
        self.assertEqual(edited["metadata"], orig_nb["cells"][2]["metadata"])
        self.assertEqual("".join(edited["source"]), "y = x + 10\ny")
        self.assertEqual(edited["outputs"], [])
        self.assertIsNone(edited["execution_count"])

    def test_add_delete_reorder_cells_in_py(self) -> None:
        orig_nb = _sample_notebook()
        py_text = (
            "# %% [code id=code-2]\n"
            "y = x + 1\n"
            "y\n\n"
            "# %%\n"
            "z = 99\n\n"
            "# %% [code id=code-1]\n"
            "x = 1  # @param {type:'integer'}\n"
            "print(x)\n"
        )

        updated = py_to_notebook(py_text, base_nb=copy.deepcopy(orig_nb))

        self.assertEqual(len(updated["cells"]), 3)
        self.assertEqual(updated["cells"][0]["id"], "code-2")
        self.assertEqual(updated["cells"][0]["outputs"], orig_nb["cells"][2]["outputs"])
        self.assertEqual(updated["cells"][1]["cell_type"], "code")
        self.assertTrue(updated["cells"][1]["id"])
        self.assertNotIn(updated["cells"][1]["id"], {"code-1", "code-2", "md-1"})
        self.assertEqual("".join(updated["cells"][1]["source"]), "z = 99")
        self.assertEqual(updated["cells"][2]["id"], "code-1")
        self.assertEqual(updated["cells"][2]["outputs"], orig_nb["cells"][1]["outputs"])

    def test_roundtrip_preserves_outputs_when_untouched_cell_ends_with_newline(self) -> None:
        orig_nb = _sample_notebook()
        orig_nb["cells"][1]["source"] = ["x = 1\n", "\n"]
        py_text = notebook_to_py(orig_nb)
        edited_py = py_text.replace("y = x + 1", "y = x + 5")

        updated = py_to_notebook(edited_py, base_nb=copy.deepcopy(orig_nb))

        untouched = updated["cells"][1]
        self.assertEqual(untouched["outputs"], orig_nb["cells"][1]["outputs"])
        self.assertEqual(untouched["execution_count"], 3)
        self.assertEqual(untouched["source"], ["x = 1\n", "\n"])

    def test_render_outputs_md_strips_ansi_truncates_and_extracts_png(self) -> None:
        png_bytes = b"\x89PNG\r\n\x1a\nfakepng"
        png_b64 = base64.b64encode(png_bytes).decode("ascii")
        long_lines = [f"line {i}\n" for i in range(200)]
        nb = {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {},
            "cells": [
                {
                    "id": "c0",
                    "cell_type": "code",
                    "metadata": {},
                    "execution_count": 1,
                    "source": ["print('hi')"],
                    "outputs": [
                        {"output_type": "stream", "name": "stdout", "text": long_lines},
                        {
                            "output_type": "error",
                            "ename": "ValueError",
                            "evalue": "bad",
                            "traceback": ["\x1b[31mValueError: bad\x1b[0m\n"],
                        },
                        {
                            "output_type": "display_data",
                            "data": {"image/png": png_b64, "text/plain": ["<Figure>"]},
                            "metadata": {},
                        },
                    ],
                }
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            assets_dir = Path(tmp) / "demo_assets"
            assets_dir.mkdir()
            stale = assets_dir / "stale.png"
            stale.write_bytes(b"old")

            md = render_outputs_md(nb, assets_dir=assets_dir, assets_rel_dir="demo_assets")

            self.assertNotIn("\x1b", md)
            self.assertIn("ValueError: bad", md)
            self.assertIn("truncated", md.lower())
            self.assertFalse(stale.exists())

            extracted = assets_dir / "cell_0_2.png"
            self.assertTrue(extracted.exists())
            self.assertEqual(extracted.read_bytes(), png_bytes)
            self.assertIn("demo_assets/cell_0_2.png", md)


class TestLocalWatcherSync(unittest.TestCase):
    def _write_sample(self, directory: Path, stem: str = "demo", nb: dict | None = None) -> Path:
        path = directory / f"{stem}.ipynb"
        path.write_text(json.dumps(nb or _sample_notebook(), indent=2), encoding="utf-8")
        return path

    def test_initial_ipynb_creates_py_and_outputs_and_no_echo_on_second_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ipynb_path = self._write_sample(root)
            state_path = root / ".nb_sync_state.json"

            first = sync_notebook_pair(ipynb_path, state_path)
            self.assertEqual(first, "ipynb_to_py")
            self.assertTrue((root / "demo.py").exists())
            self.assertTrue((root / "demo.outputs.md").exists())

            second = sync_notebook_pair(ipynb_path, state_path)
            self.assertEqual(second, "unchanged")

    def test_py_edit_patches_ipynb_without_echo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ipynb_path = self._write_sample(root)
            state_path = root / ".nb_sync_state.json"
            sync_notebook_pair(ipynb_path, state_path)

            py_path = root / "demo.py"
            py_path.write_text(
                py_path.read_text(encoding="utf-8").replace("y = x + 1", "y = x + 42"),
                encoding="utf-8",
            )

            res = sync_notebook_pair(ipynb_path, state_path)
            self.assertEqual(res, "py_to_ipynb")
            patched = json.loads(ipynb_path.read_text(encoding="utf-8"))
            self.assertEqual("".join(patched["cells"][2]["source"]), "y = x + 42\ny")
            self.assertEqual(patched["cells"][1]["outputs"], _sample_notebook()["cells"][1]["outputs"])

            again = sync_notebook_pair(ipynb_path, state_path)
            self.assertEqual(again, "unchanged")

    def test_updated_ipynb_regenerates_py_and_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ipynb_path = self._write_sample(root)
            state_path = root / ".nb_sync_state.json"
            sync_notebook_pair(ipynb_path, state_path)

            nb = json.loads(ipynb_path.read_text(encoding="utf-8"))
            nb["cells"][2]["source"] = ["y = x + 777\n", "y"]
            nb["cells"][2]["outputs"] = [
                {"output_type": "stream", "name": "stdout", "text": ["fresh colab output\n"]}
            ]
            ipynb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")

            res = sync_notebook_pair(ipynb_path, state_path)
            self.assertEqual(res, "ipynb_to_py")
            self.assertIn("y = x + 777", (root / "demo.py").read_text(encoding="utf-8"))
            self.assertIn("fresh colab output", (root / "demo.outputs.md").read_text(encoding="utf-8"))

    def test_simultaneous_change_returns_conflict_without_clobbering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ipynb_path = self._write_sample(root)
            state_path = root / ".nb_sync_state.json"
            sync_notebook_pair(ipynb_path, state_path)

            nb = json.loads(ipynb_path.read_text(encoding="utf-8"))
            nb["cells"][2]["source"] = ["y = 'from_colab'"]
            ipynb_bytes = json.dumps(nb, indent=2).encode("utf-8")
            ipynb_path.write_bytes(ipynb_bytes)

            py_path = root / "demo.py"
            py_bytes = py_path.read_text(encoding="utf-8").replace("y = x + 1", "y = 'from_local'").encode("utf-8")
            py_path.write_bytes(py_bytes)

            res = sync_notebook_pair(ipynb_path, state_path)
            self.assertEqual(res, "conflict")
            self.assertEqual(ipynb_path.read_bytes(), ipynb_bytes)
            self.assertEqual(py_path.read_bytes(), py_bytes)

    def test_watch_directory_once_processes_all_ipynb_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_sample(root, stem="alpha")
            self._write_sample(root, stem="beta")

            counts = watch_directory(root, once=True)

            self.assertEqual(counts.get("ipynb_to_py"), 2)
            self.assertTrue((root / "alpha.py").exists())
            self.assertTrue((root / "alpha.outputs.md").exists())
            self.assertTrue((root / "beta.py").exists())
            self.assertTrue((root / "beta.outputs.md").exists())

    def test_watch_directory_logs_conflict_once_per_distinct_conflict_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ipynb_path = self._write_sample(root, stem="demo")
            state_path = root / ".nb_sync_state.json"
            sync_notebook_pair(ipynb_path, state_path)

            nb = json.loads(ipynb_path.read_text(encoding="utf-8"))
            nb["cells"][2]["source"] = ["y = 'colab'"]
            ipynb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")

            py_path = root / "demo.py"
            py_path.write_text(
                py_path.read_text(encoding="utf-8").replace("y = x + 1", "y = 'local'"),
                encoding="utf-8",
            )

            buf = io.StringIO()
            with redirect_stdout(buf):
                counts = watch_directory(root, interval=0.0, max_iterations=3)

            self.assertEqual(counts.get("conflict"), 3)
            output = buf.getvalue()
            self.assertEqual(output.count("CONFLICT:"), 1)
            self.assertIn("sync demo --prefer", output)


class TestRcloneCli(unittest.TestCase):
    def _fake_runner_factory(self, remote_files: dict[str, dict]):
        calls: list[list[str]] = []

        def runner(cmd, check=True, capture_output=False, text=False):
            calls.append(list(cmd))
            sub = cmd[1]
            if sub == "lsjson":
                folder = cmd[2].rstrip("/")
                items = []
                for rpath, meta in remote_files.items():
                    parent, _, name = rpath.rpartition("/")
                    if parent == folder:
                        items.append(
                            {
                                "Path": name,
                                "Name": name,
                                "Size": len(json.dumps(meta["nb"])),
                                "ModTime": meta.get("mod_time", "2026-12-05T14:59:46Z"),
                                "IsDir": False,
                                "MimeType": meta.get("mime_type", "application/vnd.google.colaboratory"),
                            }
                        )
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(items), stderr="")

            if sub == "copyto":
                src, dst = cmd[2], cmd[3]
                if src in remote_files:
                    Path(dst).write_text(json.dumps(remote_files[src]["nb"], indent=2), encoding="utf-8")
                elif Path(src).exists():
                    remote_files[dst] = {
                        "nb": json.loads(Path(src).read_text(encoding="utf-8")),
                        "mime_type": "application/vnd.google.colaboratory",
                    }
                else:
                    raise subprocess.CalledProcessError(1, cmd, stderr="not found")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            raise AssertionError(f"Unexpected rclone subcommand: {cmd}")

        return runner, calls

    def test_list_remote_notebooks_parses_rclone_lsjson(self) -> None:
        runner, _ = self._fake_runner_factory(
            {
                "gdrive:Data Science/notebooks/tempipynb": {"nb": _sample_notebook()},
                "gdrive:Colab Notebooks/Untitled0.ipynb": {"nb": _sample_notebook()},
            }
        )
        rows = list_remote_notebooks(runner=runner)
        paths = {r["remote_path"] for r in rows}
        self.assertEqual(
            paths,
            {
                "gdrive:Data Science/notebooks/tempipynb",
                "gdrive:Colab Notebooks/Untitled0.ipynb",
            },
        )
        first = rows[0]
        self.assertIn("name", first)
        self.assertIn("size", first)
        self.assertIn("mod_time", first)
        self.assertIn("mime_type", first)

    def test_pull_extensionless_and_suffixed_notebooks(self) -> None:
        runner, _ = self._fake_runner_factory(
            {
                "gdrive:Data Science/notebooks/tempipynb": {"nb": _sample_notebook()},
                "gdrive:Colab Notebooks/Untitled0.ipynb": {"nb": _sample_notebook()},
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            remote_dir = Path(tmp)

            p1 = pull_notebook("tempipynb", remote_dir, runner=runner)
            self.assertEqual(p1, remote_dir / "tempipynb.ipynb")
            self.assertTrue((remote_dir / "tempipynb.py").exists())
            self.assertTrue((remote_dir / "tempipynb.outputs.md").exists())

            p2 = pull_notebook("gdrive:Colab Notebooks/Untitled0.ipynb", remote_dir, runner=runner)
            self.assertEqual(p2, remote_dir / "Untitled0.ipynb")
            self.assertTrue((remote_dir / "Untitled0.py").exists())
            self.assertTrue((remote_dir / "Untitled0.outputs.md").exists())

            state = load_state(remote_dir / ".nb_sync_state.json")
            self.assertEqual(
                state["notebooks"]["tempipynb"]["remote_path"],
                "gdrive:Data Science/notebooks/tempipynb",
            )
            self.assertEqual(
                state["notebooks"]["Untitled0"]["remote_path"],
                "gdrive:Colab Notebooks/Untitled0.ipynb",
            )

    def test_push_syncs_pending_py_edits_then_uploads_to_exact_remote_path(self) -> None:
        remote_files = {
            "gdrive:Data Science/notebooks/tempipynb": {"nb": _sample_notebook()},
        }
        runner, calls = self._fake_runner_factory(remote_files)
        with tempfile.TemporaryDirectory() as tmp:
            remote_dir = Path(tmp)
            pull_notebook("tempipynb", remote_dir, runner=runner)

            py_path = remote_dir / "tempipynb.py"
            py_path.write_text(
                py_path.read_text(encoding="utf-8").replace("y = x + 1", "y = x + 999"),
                encoding="utf-8",
            )

            pushed_to = push_notebook("tempipynb", remote_dir, runner=runner)
            self.assertEqual(pushed_to, "gdrive:Data Science/notebooks/tempipynb")
            uploaded_nb = remote_files["gdrive:Data Science/notebooks/tempipynb"]["nb"]
            self.assertEqual("".join(uploaded_nb["cells"][2]["source"]), "y = x + 999\ny")
            self.assertEqual(
                calls[-1][:4],
                ["rclone", "copyto", str(remote_dir / "tempipynb.ipynb"), "gdrive:Data Science/notebooks/tempipynb"],
            )

    def test_push_raises_when_remote_path_unknown(self) -> None:
        runner, _ = self._fake_runner_factory({})
        with tempfile.TemporaryDirectory() as tmp:
            remote_dir = Path(tmp)
            (remote_dir / "unknown.ipynb").write_text(json.dumps(_sample_notebook()), encoding="utf-8")
            with self.assertRaises(ValueError):
                push_notebook("unknown", remote_dir, runner=runner)

    def test_push_prefer_py_and_cli_sync_resolve_conflict(self) -> None:
        remote_files = {
            "gdrive:Data Science/notebooks/tempipynb": {"nb": _sample_notebook()},
        }
        runner, _ = self._fake_runner_factory(remote_files)
        with tempfile.TemporaryDirectory() as tmp:
            remote_dir = Path(tmp)
            pull_notebook("tempipynb", remote_dir, runner=runner)

            ipynb_path = remote_dir / "tempipynb.ipynb"
            nb = json.loads(ipynb_path.read_text(encoding="utf-8"))
            nb["cells"][2]["source"] = ["y = 'colab'"]
            ipynb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")

            py_path = remote_dir / "tempipynb.py"
            py_path.write_text(
                py_path.read_text(encoding="utf-8").replace("y = x + 1", "y = 'resolved'"),
                encoding="utf-8",
            )

            with self.assertRaises(RuntimeError):
                push_notebook("tempipynb", remote_dir, runner=runner)

            pushed = push_notebook("tempipynb", remote_dir, runner=runner, prefer="py")
            self.assertEqual(pushed, "gdrive:Data Science/notebooks/tempipynb")
            self.assertEqual(
                "".join(remote_files["gdrive:Data Science/notebooks/tempipynb"]["nb"]["cells"][2]["source"]),
                "y = 'resolved'\ny",
            )

            # Create another conflict and resolve locally via `main(["sync", ...])`
            nb2 = json.loads(ipynb_path.read_text(encoding="utf-8"))
            nb2["cells"][2]["source"] = ["y = 'colab2'"]
            ipynb_path.write_text(json.dumps(nb2, indent=2), encoding="utf-8")
            py_path.write_text(
                py_path.read_text(encoding="utf-8").replace("y = 'resolved'", "y = 'local2'"),
                encoding="utf-8",
            )

            rc = main(["sync", "tempipynb", "--dir", str(remote_dir), "--prefer", "ipynb"])
            self.assertEqual(rc, 0)
            self.assertIn("y = 'colab2'", py_path.read_text(encoding="utf-8"))

    def test_rclone_failure_surfaces_stderr_and_main_returns_1(self) -> None:
        def failing_runner(cmd, check=True, capture_output=False, text=False):
            raise subprocess.CalledProcessError(
                returncode=1,
                cmd=cmd,
                output="",
                stderr="ERROR : token expired",
            )

        with self.assertRaises(RuntimeError) as ctx:
            list_remote_notebooks(runner=failing_runner)
        self.assertIn("token expired", str(ctx.exception))

        err_buf = io.StringIO()
        with mock.patch("notebooks.nb_sync.subprocess.run", side_effect=failing_runner), redirect_stderr(err_buf):
            rc = main(["list"])
        self.assertEqual(rc, 1)
        self.assertIn("token expired", err_buf.getvalue())


class TestColabRunCli(unittest.TestCase):
    def test_run_ephemeral_session_syncs_py_executes_and_ingests_outputs(self) -> None:
        png_bytes = b"\x89PNG\r\n\x1a\ncolabplot"
        png_b64 = base64.b64encode(png_bytes).decode("ascii")

        with tempfile.TemporaryDirectory() as tmp:
            remote_dir = Path(tmp)
            ipynb_path = remote_dir / "demo.ipynb"
            ipynb_path.write_text(json.dumps(_sample_notebook(), indent=2), encoding="utf-8")
            state_path = remote_dir / ".nb_sync_state.json"
            sync_notebook_pair(ipynb_path, state_path)

            py_path = remote_dir / "demo.py"
            py_path.write_text(
                py_path.read_text(encoding="utf-8").replace("y = x + 1", "y = x + 50"),
                encoding="utf-8",
            )

            calls: list[list[str]] = []
            seen_source_at_exec: list[str] = []

            def fake_colab(cmd, check=False, capture_output=False, text=False):
                calls.append(list(cmd))
                sub = cmd[1]
                if sub in ("new", "stop"):
                    return subprocess.CompletedProcess(cmd, 0)
                if sub == "exec":
                    file_idx = cmd.index("-f") + 1
                    exec_ipynb = Path(cmd[file_idx])
                    nb = json.loads(exec_ipynb.read_text(encoding="utf-8"))
                    seen_source_at_exec.append("".join(nb["cells"][2]["source"]))
                    nb["cells"][2]["outputs"] = [
                        {"output_type": "stream", "name": "stdout", "text": ["colab gpu ok\n"]},
                        {
                            "output_type": "display_data",
                            "data": {"image/png": png_b64, "text/plain": ["<Figure>"]},
                            "metadata": {},
                        },
                    ]
                    out_path = exec_ipynb.with_name(f"{exec_ipynb.stem}_output.ipynb")
                    out_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 0)
                raise AssertionError(f"Unexpected colab command: {cmd}")

            with mock.patch("notebooks.nb_sync.resolve_colab_bin", return_value="/usr/local/bin/colab"):
                out_ipynb, rc = run_notebook(
                    "demo",
                    remote_dir,
                    gpu="T4",
                    timeout=120.0,
                    env_vars=["FOO=bar"],
                    colab_runner=fake_colab,
                )

            self.assertEqual(rc, 0)
            self.assertEqual(out_ipynb, ipynb_path)
            self.assertEqual(seen_source_at_exec, ["y = x + 50\ny"])
            self.assertEqual([c[1] for c in calls], ["new", "exec", "stop"])
            self.assertIn("--gpu", calls[0])
            self.assertIn("T4", calls[0])
            self.assertIn("--timeout", calls[1])
            self.assertIn("120.0", calls[1])
            self.assertIn("--env", calls[1])
            self.assertIn("FOO=bar", calls[1])

            self.assertFalse((remote_dir / "demo_output.ipynb").exists())
            outputs_md = (remote_dir / "demo.outputs.md").read_text(encoding="utf-8")
            self.assertIn("colab gpu ok", outputs_md)
            self.assertIn("demo_assets/cell_2_1.png", outputs_md)
            self.assertEqual((remote_dir / "demo_assets" / "cell_2_1.png").read_bytes(), png_bytes)
            self.assertEqual(sync_notebook_pair(ipynb_path, state_path), "unchanged")

    def test_run_reuses_active_session_and_syncs_error_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            remote_dir = Path(tmp)
            ipynb_path = remote_dir / "demo.ipynb"
            ipynb_path.write_text(json.dumps(_sample_notebook(), indent=2), encoding="utf-8")
            sync_notebook_pair(ipynb_path, remote_dir / ".nb_sync_state.json")

            calls: list[list[str]] = []

            def fake_colab(cmd, check=False, capture_output=False, text=False):
                calls.append(list(cmd))
                sub = cmd[1]
                if sub == "status":
                    return subprocess.CompletedProcess(cmd, 0, stdout="[dev] ep | IDLE\n", stderr="")
                if sub == "exec":
                    exec_ipynb = Path(cmd[cmd.index("-f") + 1])
                    nb = json.loads(exec_ipynb.read_text(encoding="utf-8"))
                    nb["cells"][2]["outputs"] = [
                        {
                            "output_type": "error",
                            "ename": "ZeroDivisionError",
                            "evalue": "division by zero",
                            "traceback": ["ZeroDivisionError: division by zero\n"],
                        }
                    ]
                    exec_ipynb.with_name(f"{exec_ipynb.stem}_output.ipynb").write_text(
                        json.dumps(nb, indent=2),
                        encoding="utf-8",
                    )
                    return subprocess.CompletedProcess(cmd, 1)
                raise AssertionError(f"Unexpected colab command: {cmd}")

            with mock.patch("notebooks.nb_sync.resolve_colab_bin", return_value="/usr/local/bin/colab"):
                _, rc = run_notebook(
                    "demo",
                    remote_dir,
                    session="dev",
                    colab_runner=fake_colab,
                )

            self.assertEqual(rc, 1)
            self.assertEqual([c[1] for c in calls], ["status", "exec"])
            outputs_md = (remote_dir / "demo.outputs.md").read_text(encoding="utf-8")
            self.assertIn("ZeroDivisionError: division by zero", outputs_md)

    def test_run_bootstraps_percent_py_and_rejects_plain_py_script(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            remote_dir = root / "remote"
            remote_dir.mkdir()

            percent_py = root / "exp.py"
            percent_py.write_text("# %% [code id=c1]\nprint('hello colab')\n", encoding="utf-8")

            def fake_colab(cmd, check=False, capture_output=False, text=False):
                sub = cmd[1]
                if sub in ("new", "stop"):
                    return subprocess.CompletedProcess(cmd, 0)
                if sub == "exec":
                    exec_ipynb = Path(cmd[cmd.index("-f") + 1])
                    nb = json.loads(exec_ipynb.read_text(encoding="utf-8"))
                    nb["cells"][0]["outputs"] = [
                        {"output_type": "stream", "name": "stdout", "text": ["hello colab\n"]}
                    ]
                    exec_ipynb.with_name(f"{exec_ipynb.stem}_output.ipynb").write_text(
                        json.dumps(nb, indent=2),
                        encoding="utf-8",
                    )
                    return subprocess.CompletedProcess(cmd, 0)
                raise AssertionError(f"Unexpected colab command: {cmd}")

            with mock.patch("notebooks.nb_sync.resolve_colab_bin", return_value="/usr/local/bin/colab"):
                out_ipynb, rc = run_notebook(
                    str(percent_py),
                    remote_dir,
                    colab_runner=fake_colab,
                )

            self.assertEqual(rc, 0)
            self.assertEqual(out_ipynb, root / "exp.ipynb")
            self.assertTrue((root / "exp.outputs.md").exists())
            self.assertIn("hello colab", (root / "exp.outputs.md").read_text(encoding="utf-8"))

            plain_py = root / "helper.py"
            plain_py.write_text("print('plain script')\n", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                run_notebook(str(plain_py), remote_dir, colab_runner=fake_colab)
            self.assertEqual(plain_py.read_text(encoding="utf-8"), "print('plain script')\n")

    def test_run_conflict_aborts_before_creating_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            remote_dir = Path(tmp)
            ipynb_path = remote_dir / "demo.ipynb"
            ipynb_path.write_text(json.dumps(_sample_notebook(), indent=2), encoding="utf-8")
            sync_notebook_pair(ipynb_path, remote_dir / ".nb_sync_state.json")

            nb = json.loads(ipynb_path.read_text(encoding="utf-8"))
            nb["cells"][2]["source"] = ["y = 'remote'"]
            ipynb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")

            py_path = remote_dir / "demo.py"
            py_path.write_text(
                py_path.read_text(encoding="utf-8").replace("y = x + 1", "y = 'local'"),
                encoding="utf-8",
            )

            called = []
            with self.assertRaises(RuntimeError):
                run_notebook(
                    "demo",
                    remote_dir,
                    colab_runner=lambda cmd, **kw: called.append(cmd),
                )
            self.assertEqual(called, [])

    def test_cli_run_subcommand_and_push_integration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            remote_dir = Path(tmp)
            ipynb_path = remote_dir / "demo.ipynb"
            ipynb_path.write_text(json.dumps(_sample_notebook(), indent=2), encoding="utf-8")
            state_path = remote_dir / ".nb_sync_state.json"
            sync_notebook_pair(ipynb_path, state_path)
            state = load_state(state_path)
            state["notebooks"]["demo"]["remote_path"] = "gdrive:Data Science/notebooks/demo"
            (remote_dir / ".nb_sync_state.json").write_text(json.dumps(state), encoding="utf-8")

            sub_calls: list[list[str]] = []

            def fake_subprocess(cmd, check=False, capture_output=False, text=False):
                sub_calls.append(list(cmd))
                exe = Path(cmd[0]).name
                if exe == "colab":
                    sub = cmd[3] if cmd[1] == "--auth" else cmd[1]
                    if sub in ("new", "drivemount", "stop"):
                        return subprocess.CompletedProcess(cmd, 0)
                    if sub == "exec":
                        exec_ipynb = Path(cmd[cmd.index("-f") + 1])
                        nb = json.loads(exec_ipynb.read_text(encoding="utf-8"))
                        nb["cells"][2]["outputs"] = [
                            {"output_type": "stream", "name": "stdout", "text": ["pushed ok\n"]}
                        ]
                        exec_ipynb.with_name(f"{exec_ipynb.stem}_output.ipynb").write_text(
                            json.dumps(nb, indent=2),
                            encoding="utf-8",
                        )
                        return subprocess.CompletedProcess(cmd, 0)
                if exe == "rclone":
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                raise AssertionError(f"Unexpected subprocess: {cmd}")

            with (
                mock.patch("notebooks.nb_sync.resolve_colab_bin", return_value="/usr/local/bin/colab"),
                mock.patch("notebooks.nb_sync.subprocess.run", side_effect=fake_subprocess),
            ):
                rc = main(
                    [
                        "run",
                        "demo",
                        "--dir",
                        str(remote_dir),
                        "--auth",
                        "adc",
                        "--drivemount",
                        "--push",
                    ]
                )

            self.assertEqual(rc, 0)
            self.assertEqual([Path(c[0]).name for c in sub_calls], ["colab", "colab", "colab", "colab", "rclone"])
            self.assertEqual(sub_calls[0][1:3], ["--auth", "adc"])
            self.assertEqual(sub_calls[1][3], "drivemount")
            self.assertEqual(sub_calls[4][:3], ["rclone", "copyto", str(ipynb_path)])
            self.assertEqual(sub_calls[4][3], "gdrive:Data Science/notebooks/demo")


if __name__ == "__main__":
    unittest.main()
