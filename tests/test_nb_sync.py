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
    sync_named_notebook,
    sync_notebook_pair,
    watch_directory,
)
import notebooks.nb_sync as nb_sync_mod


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
    def setUp(self) -> None:
        # Keep non-PDF unit tests fast: never spawn real nbconvert/LaTeX here.
        patcher = mock.patch.object(nb_sync_mod, "export_notebook_pdf", side_effect=_fake_pdf_export)
        self.export_pdf_mock = patcher.start()
        self.addCleanup(patcher.stop)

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
    def setUp(self) -> None:
        # Keep non-PDF unit tests fast: never spawn real nbconvert/LaTeX here.
        patcher = mock.patch.object(nb_sync_mod, "export_notebook_pdf", side_effect=_fake_pdf_export)
        self.export_pdf_mock = patcher.start()
        self.addCleanup(patcher.stop)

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


class TestSyncBootstrap(unittest.TestCase):
    def setUp(self) -> None:
        # Keep non-PDF unit tests fast: never spawn real nbconvert/LaTeX here.
        patcher = mock.patch.object(nb_sync_mod, "export_notebook_pdf", side_effect=_fake_pdf_export)
        self.export_pdf_mock = patcher.start()
        self.addCleanup(patcher.stop)

    def test_sync_bootstraps_percent_py_and_rejects_plain_py_script(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            remote_dir = root / "remote"
            remote_dir.mkdir()

            percent_py = root / "exp.py"
            percent_py.write_text("# %% [code id=c1]\nprint('hello ssh')\n", encoding="utf-8")

            result = sync_named_notebook(str(percent_py), remote_dir)
            self.assertEqual(result, "py_to_ipynb")
            self.assertTrue((root / "exp.ipynb").exists())
            self.assertTrue((root / "exp.outputs.md").exists())

            plain_py = root / "helper.py"
            plain_py.write_text("print('plain script')\n", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                sync_named_notebook(str(plain_py), remote_dir)
            self.assertEqual(plain_py.read_text(encoding="utf-8"), "print('plain script')\n")


# ---------------------------------------------------------------------------
# PDF export (nbconvert -> <stem>.pdf) — TDD tests written before implementation
# ---------------------------------------------------------------------------


def _fake_pdf_export(ipynb_path, output_pdf_path=None, runner=None) -> Path:
    """Stand-in for export_notebook_pdf that keeps non-PDF unit tests fast."""
    dest = Path(output_pdf_path) if output_pdf_path is not None else Path(ipynb_path).with_suffix(".pdf")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b"%PDF-1.4 fake-export\n")
    return dest


def _fake_nbconvert_runner(fail_pdf: bool = False, empty_pdf: bool = False):
    """Fake run_fn emulating ``python -m nbconvert --to pdf|html`` and google-chrome."""

    def runner(cmd, check=True, capture_output=False, text=False):
        if cmd[1:3] == ["-m", "nbconvert"]:
            to = cmd[cmd.index("--to") + 1]
            outdir = Path(cmd[cmd.index("--output-dir") + 1])
            outname = cmd[cmd.index("--output") + 1]
            if to == "pdf":
                if fail_pdf:
                    raise subprocess.CalledProcessError(1, cmd, output="", stderr="! LaTeX Error: boom")
                (outdir / f"{outname}.pdf").write_bytes(b"" if empty_pdf else b"%PDF-1.4 fake-latex\n")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if to == "html":
                (outdir / f"{outname}.html").write_text("<html>fake</html>", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            raise AssertionError(f"unexpected nbconvert --to {to}: {cmd}")
        if cmd[0].endswith("google-chrome"):
            target = [a for a in cmd if a.startswith("--print-to-pdf=")][0].split("=", 1)[1]
            Path(target).write_bytes(b"%PDF-1.4 fake-chrome\n")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"unexpected command: {cmd}")

    return runner


def _recording(base_runner):
    calls: list[list[str]] = []

    def runner(cmd, **kwargs):
        calls.append(list(cmd))
        return base_runner(cmd, **kwargs)

    return runner, calls


class TestExportNotebookPdf(unittest.TestCase):
    """export_notebook_pdf: LaTeX primary path, Chrome fallback, atomic output, cleanup."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ipynb = self.root / "demo.ipynb"
        self.ipynb.write_text(json.dumps(_sample_notebook(), indent=2), encoding="utf-8")
        for attr, value in (
            ("_find_nbconvert_python", Path("/usr/bin/fake-python")),
            ("_find_chrome", None),
        ):
            patcher = mock.patch.object(nb_sync_mod, attr, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_primary_latex_path_builds_expected_command_and_places_pdf(self) -> None:
        runner, calls = _recording(_fake_nbconvert_runner())

        dest = nb_sync_mod.export_notebook_pdf(self.ipynb, runner=runner)

        self.assertEqual(dest, self.ipynb.with_suffix(".pdf"))
        self.assertTrue(dest.exists())
        self.assertTrue(dest.read_bytes().startswith(b"%PDF-"))
        self.assertEqual(len(calls), 1)
        pdf_cmd = calls[0]
        self.assertEqual(
            pdf_cmd,
            [
                "/usr/bin/fake-python",
                "-m",
                "nbconvert",
                "--to",
                "pdf",
                str(self.ipynb),
                "--output-dir",
                pdf_cmd[pdf_cmd.index("--output-dir") + 1],
                "--output",
                "demo",
            ],
        )
        tmpdir = Path(pdf_cmd[pdf_cmd.index("--output-dir") + 1])
        self.assertFalse(tmpdir.exists())  # .tex/.aux artifacts lived in a removed temp dir
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["demo.ipynb", "demo.pdf"])

    def test_chrome_fallback_when_latex_pdf_fails(self) -> None:
        runner, calls = _recording(_fake_nbconvert_runner(fail_pdf=True))
        dest_path = self.root / "out" / "manual.pdf"
        with mock.patch.object(nb_sync_mod, "_find_chrome", return_value="/usr/bin/google-chrome"):
            dest = nb_sync_mod.export_notebook_pdf(self.ipynb, output_pdf_path=dest_path, runner=runner)

        self.assertEqual(dest, dest_path)
        self.assertTrue(dest.read_bytes().startswith(b"%PDF-1.4 fake-chrome"))
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0][calls[0].index("--to") + 1], "pdf")
        self.assertEqual(calls[1][calls[1].index("--to") + 1], "html")
        chrome_cmd = calls[2]
        self.assertEqual(chrome_cmd[0], "/usr/bin/google-chrome")
        for flag in ("--headless", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer"):
            self.assertIn(flag, chrome_cmd)
        self.assertTrue(chrome_cmd[-1].startswith("file://"))
        self.assertIn("demo.html", chrome_cmd[-1])
        print_target = [a for a in chrome_cmd if a.startswith("--print-to-pdf=")][0].split("=", 1)[1]
        self.assertFalse(Path(print_target).exists())  # chrome wrote inside the removed tmpdir
        self.assertEqual(sorted(p.name for p in dest_path.parent.iterdir()), ["manual.pdf"])

    def test_raises_runtime_error_with_install_hint_when_latex_fails_and_no_chrome(self) -> None:
        runner = _fake_nbconvert_runner(fail_pdf=True)

        with self.assertRaises(RuntimeError) as ctx:
            nb_sync_mod.export_notebook_pdf(self.ipynb, runner=runner)

        self.assertIn("nbconvert", str(ctx.exception))
        self.assertFalse((self.root / "demo.pdf").exists())
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["demo.ipynb"])

    def test_rejects_empty_pdf_output(self) -> None:
        runner = _fake_nbconvert_runner(empty_pdf=True)

        with self.assertRaises(RuntimeError):
            nb_sync_mod.export_notebook_pdf(self.ipynb, runner=runner)

        self.assertFalse((self.root / "demo.pdf").exists())

    def test_missing_notebook_raises_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            nb_sync_mod.export_notebook_pdf(self.root / "nope.ipynb", runner=_fake_nbconvert_runner())

    def test_raises_runtime_error_when_no_nbconvert_interpreter_available(self) -> None:
        with mock.patch.object(
            nb_sync_mod,
            "_find_nbconvert_python",
            side_effect=RuntimeError("nbconvert is required for PDF export; install hint"),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                nb_sync_mod.export_notebook_pdf(self.ipynb, runner=_fake_nbconvert_runner())
        self.assertIn("install hint", str(ctx.exception))


class TestSyncPdfIntegration(unittest.TestCase):
    """sync/bootstrap/CLI PDF behavior via the real export path with a fake nbconvert runner."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        patcher = mock.patch.object(
            nb_sync_mod, "_find_nbconvert_python", return_value=Path("/usr/bin/fake-python")
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        chrome_patcher = mock.patch.object(nb_sync_mod, "_find_chrome", return_value=None)
        chrome_patcher.start()
        self.addCleanup(chrome_patcher.stop)

    def _write_sample(self, stem: str = "demo") -> Path:
        ipynb_path = self.root / f"{stem}.ipynb"
        ipynb_path.write_text(json.dumps(_sample_notebook(), indent=2), encoding="utf-8")
        return ipynb_path

    def test_ipynb_to_py_sync_creates_pdf(self) -> None:
        ipynb_path = self._write_sample()
        state_path = self.root / ".nb_sync_state.json"

        result = nb_sync_mod.sync_notebook_pair(ipynb_path, state_path, pdf_runner=_fake_nbconvert_runner())

        self.assertEqual(result, "ipynb_to_py")
        pdf_path = self.root / "demo.pdf"
        self.assertTrue(pdf_path.exists())
        self.assertTrue(pdf_path.read_bytes().startswith(b"%PDF-"))

    def test_py_to_ipynb_sync_regenerates_pdf(self) -> None:
        ipynb_path = self._write_sample()
        state_path = self.root / ".nb_sync_state.json"
        self.assertEqual(
            nb_sync_mod.sync_notebook_pair(ipynb_path, state_path, export_pdf=False), "ipynb_to_py"
        )
        self.assertFalse((self.root / "demo.pdf").exists())

        py_path = self.root / "demo.py"
        py_path.write_text(
            py_path.read_text(encoding="utf-8").replace("y = x + 1", "y = x + 42"),
            encoding="utf-8",
        )

        result = nb_sync_mod.sync_notebook_pair(ipynb_path, state_path, pdf_runner=_fake_nbconvert_runner())

        self.assertEqual(result, "py_to_ipynb")
        pdf_path = self.root / "demo.pdf"
        self.assertTrue(pdf_path.exists())
        self.assertTrue(pdf_path.read_bytes().startswith(b"%PDF-"))

    def test_unchanged_sync_exports_missing_pdf(self) -> None:
        ipynb_path = self._write_sample()
        state_path = self.root / ".nb_sync_state.json"
        self.assertEqual(
            nb_sync_mod.sync_notebook_pair(ipynb_path, state_path, export_pdf=False), "ipynb_to_py"
        )

        result = nb_sync_mod.sync_notebook_pair(ipynb_path, state_path, pdf_runner=_fake_nbconvert_runner())

        self.assertEqual(result, "unchanged")
        self.assertTrue((self.root / "demo.pdf").exists())

    def test_unchanged_sync_skips_pdf_export_when_pdf_exists(self) -> None:
        ipynb_path = self._write_sample()
        state_path = self.root / ".nb_sync_state.json"
        self.assertEqual(
            nb_sync_mod.sync_notebook_pair(ipynb_path, state_path, pdf_runner=_fake_nbconvert_runner()),
            "ipynb_to_py",
        )
        runner, calls = _recording(_fake_nbconvert_runner())

        result = nb_sync_mod.sync_notebook_pair(ipynb_path, state_path, pdf_runner=runner)

        self.assertEqual(result, "unchanged")
        self.assertEqual(calls, [])

    def test_bootstrap_percent_py_creates_pdf(self) -> None:
        percent_py = self.root / "exp.py"
        percent_py.write_text("# %% [code id=c1]\nprint('hello pdf')\n", encoding="utf-8")
        ws = self.root / "ws"
        ws.mkdir()

        result = nb_sync_mod.sync_named_notebook(str(percent_py), ws, pdf_runner=_fake_nbconvert_runner())

        self.assertEqual(result, "py_to_ipynb")
        pdf_path = self.root / "exp.pdf"
        self.assertTrue(pdf_path.exists())
        self.assertTrue(pdf_path.read_bytes().startswith(b"%PDF-"))

    def test_main_sync_no_pdf_flag_skips_export(self) -> None:
        self._write_sample()

        with mock.patch.object(nb_sync_mod, "export_notebook_pdf", side_effect=_fake_pdf_export) as fake:
            rc = nb_sync_mod.main(["sync", "demo", "--dir", str(self.root), "--no-pdf"])

        self.assertEqual(rc, 0)
        fake.assert_not_called()
        self.assertFalse((self.root / "demo.pdf").exists())

    def test_main_pdf_subcommand_exports_synced_notebook(self) -> None:
        ipynb_path = self._write_sample()
        state_path = self.root / ".nb_sync_state.json"
        self.assertEqual(
            nb_sync_mod.sync_notebook_pair(ipynb_path, state_path, export_pdf=False), "ipynb_to_py"
        )

        with mock.patch.object(nb_sync_mod, "export_notebook_pdf", side_effect=_fake_pdf_export) as fake:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = nb_sync_mod.main(["pdf", "demo", "--dir", str(self.root)])

        self.assertEqual(rc, 0)
        fake.assert_called_once()
        args, _ = fake.call_args
        self.assertEqual(Path(args[0]), ipynb_path)
        self.assertIn("demo.pdf", buf.getvalue())
        self.assertTrue((self.root / "demo.pdf").exists())
        self.assertTrue((self.root / "demo.pdf").read_bytes().startswith(b"%PDF-"))


class TestBareStemRepoResolution(unittest.TestCase):
    """Bare stems resolve inside the repo notebooks tree; explicit --dir stays isolated."""

    def test_bare_stem_falls_back_to_repo_notebook_dir(self) -> None:
        expected = Path(nb_sync_mod.__file__).resolve().parent / "eda" / "eda.ipynb"
        self.assertTrue(expected.exists(), "notebooks/eda/eda.ipynb should exist after the rename")

        self.assertEqual(
            nb_sync_mod._resolve_local_notebook("eda", nb_sync_mod.DEFAULT_LOCAL_REMOTE_DIR),
            expected,
        )

    def test_bare_stem_py_companion_fallback_uses_module_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            modules_dir = Path(tmp)
            (modules_dir / "solo").mkdir()
            (modules_dir / "solo" / "solo.py").write_text(
                "# %% [code id=c1]\nprint('x')\n", encoding="utf-8"
            )

            with mock.patch.object(nb_sync_mod, "_MODULE_DIR", modules_dir):
                self.assertEqual(
                    nb_sync_mod._resolve_local_notebook("solo", nb_sync_mod.DEFAULT_LOCAL_REMOTE_DIR),
                    modules_dir / "solo" / "solo.ipynb",
                )

    def test_explicit_remote_dir_stays_isolated_from_repo_notebooks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            remote_dir = Path(tmp)
            (remote_dir / "demo.ipynb").write_text(json.dumps(_sample_notebook()), encoding="utf-8")

            self.assertEqual(
                nb_sync_mod._resolve_local_notebook("demo", remote_dir), remote_dir / "demo.ipynb"
            )
            # Unknown bare stem in an explicit dir must NOT leak into the repo notebooks tree.
            self.assertEqual(
                nb_sync_mod._resolve_local_notebook("eda", remote_dir), remote_dir / "eda.ipynb"
            )

    def test_pull_and_watch_default_workspace_use_topic_dir_without_creating_remote(self) -> None:
        sample_nb = _sample_notebook()
        lsjson_rows = json.dumps(
            [{"Name": "topic.ipynb", "Size": 100, "ModTime": "2026-12-01T00:00:00Z", "MimeType": ""}]
        )

        def fake_rclone(cmd, check=True, capture_output=False, text=False):
            if cmd[1] == "lsjson":
                if "Colab" in cmd[2]:
                    return subprocess.CompletedProcess(cmd, 0, stdout="[]", stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout=lsjson_rows, stderr="")
            if cmd[1] == "copyto":
                Path(cmd[3]).write_text(json.dumps(sample_nb), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            raise AssertionError(cmd)

        with tempfile.TemporaryDirectory() as tmp:
            modules_dir = Path(tmp)
            default_remote = modules_dir / "remote"
            with (
                mock.patch.object(nb_sync_mod, "_MODULE_DIR", modules_dir),
                mock.patch.object(nb_sync_mod, "DEFAULT_LOCAL_REMOTE_DIR", default_remote),
                mock.patch.object(nb_sync_mod, "export_notebook_pdf") as mock_pdf,
            ):
                def _fake_pdf(ipynb_path: Path, output_pdf_path: Path | None = None, **_kw):
                    target = output_pdf_path or ipynb_path.with_suffix(".pdf")
                    target.write_bytes(b"%PDF-1.7\n")
                    return target

                mock_pdf.side_effect = _fake_pdf
                pulled = nb_sync_mod.pull_notebook("topic", default_remote, runner=fake_rclone)
                self.assertEqual(pulled, modules_dir / "topic" / "topic.ipynb")
                self.assertFalse(default_remote.exists())
                counts = nb_sync_mod.watch_directory(default_remote, once=True)
                self.assertFalse(default_remote.exists())
                self.assertEqual(counts["unchanged"], 1)

    def test_watch_continues_after_pdf_runtime_error_unless_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ipynb_path = root / "demo.ipynb"
            ipynb_path.write_text(json.dumps(_sample_notebook()), encoding="utf-8")
            with mock.patch.object(
                nb_sync_mod, "export_notebook_pdf", side_effect=RuntimeError("latex missing")
            ):
                with self.assertRaises(RuntimeError):
                    nb_sync_mod.watch_directory(root, once=True)
                err_buf = io.StringIO()
                with redirect_stderr(err_buf):
                    counts = nb_sync_mod.watch_directory(root, interval=0.0, once=False, max_iterations=1)
                self.assertEqual(counts["unchanged"], 0)
                self.assertIn("latex missing", err_buf.getvalue())


class TestRealPdfExportSmoke(unittest.TestCase):
    """Real nbconvert round-trip (slow: invokes LaTeX); skipped if nbconvert is missing."""

    def test_real_nbconvert_export_writes_pdf_header_bytes(self) -> None:
        try:
            nb_sync_mod._find_nbconvert_python()
        except RuntimeError as exc:
            self.skipTest(f"nbconvert unavailable: {exc}")

        nb = {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
            "cells": [
                {
                    "id": "c1",
                    "cell_type": "code",
                    "metadata": {},
                    "execution_count": 1,
                    "outputs": [],
                    "source": ["print('hello pdf')"],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ipynb_path = root / "tiny.ipynb"
            ipynb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")

            pdf_path = nb_sync_mod.export_notebook_pdf(ipynb_path)

            self.assertEqual(pdf_path, ipynb_path.with_suffix(".pdf"))
            data = pdf_path.read_bytes()
            self.assertGreater(len(data), 1000)
            self.assertTrue(data.startswith(b"%PDF-"))


if __name__ == "__main__":
    unittest.main()
