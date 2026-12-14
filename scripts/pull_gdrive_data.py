"""Reproducible Google Drive -> ./data/ pull tool for the issue-to-code pipeline.

Downloads the pipeline's Drive outputs (steps 1-7, the precomputed EDA cache,
and the step 5/6/7 manifests) with rclone into a local data directory, then
verifies the result against per-repo manifest entries and per-file Drive
listings. Top-level manifest totals are known-stale and are never read.

Drive layout (verified):
  - steps 1-6 live under "gdrive:<drive-root>/<stage>_output/" with
    --drive-root defaulting to "Data Science/data";
  - step 7 lives in the folder with ID STEP7_ROOT_FOLDER_ID, pulled with the
    bare source "gdrive:" plus --drive-root-folder-id (own rclone invocation,
    because that flag remaps the remote root for the whole command);
  - the EDA cache prefix "Data Science/colab_outputs/eda_cache" is fixed and
    unaffected by --drive-root;
  - step3's data.zip and step5_output_backup/ duplicates are excluded by
    construction (step3 copies only prs/ and tasks/; step5 adds an --exclude).

Exclusions of whole-corpus stages: --repos never filters step1/step2.

Repo-stem matching for --repos: shard files are matched per stage through
normalize_repo_stem, plus stage-specific shard suffixes (step3 "-prs") and,
for step4's nested "tasks/<owner>/<repo>/part-*.parquet" layout, the
normalized owner/repo path components. Offline stem validation (dry-run,
before manifests are downloaded) falls back to a small built-in example pool
("alpha", "beta") so unknown-stem suggestions remain deterministic.

Exit codes: 0 success, 1 rclone/verification failure, 2 usage/unknown-stem.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

STAGES: tuple[str, ...] = (
    "step1", "step2", "step3", "step4", "step5", "step6", "step7", "eda_cache", "manifests",
)
STEP7_ROOT_FOLDER_ID = "1CWMG-TTZpGyZ-4X3tkBy5hCTqYfQ_szV"
EDA_CACHE_DRIVE_PREFIX = "Data Science/colab_outputs/eda_cache"
DEFAULT_DRIVE_ROOT = "Data Science/data"
PER_REPO_STAGES: tuple[str, ...] = ("step3", "step4", "step5", "step6", "step7")
MANIFEST_STAGES: tuple[str, ...] = ("step5", "step6", "step7")
MANIFEST_NAMES: tuple[str, ...] = (
    "step5_gdrive_manifest.json",
    "step6_gdrive_manifest.json",
    "step7_gdrive_manifest.json",
    "manifest_summary_steps_5_6_7.json",
)
REPO_FILE_SUFFIXES: tuple[str, ...] = ("-pairs", "-mined", "-filtered", "-task-instances")
STAGE_SHARD_SUFFIXES: dict[str, tuple[str, ...]] = {"step3": ("-prs",)}
EXAMPLE_STEMS: tuple[str, ...] = ("alpha", "beta")


def normalize_repo_stem(raw: str | None) -> str:
    if raw is None:
        return ""
    text = str(raw).strip().replace("\\", "/")
    if not text:
        return ""
    last = text.rsplit("/", 1)[-1]
    root, ext = os.path.splitext(last)
    if ext and root and root != ".":
        stem = last
        while True:
            part_root, part_ext = os.path.splitext(stem)
            if part_ext and part_root and part_root != ".":
                stem = part_root
            else:
                break
    elif "/" in text:
        stem = text.replace("/", "__")
    else:
        stem = text
    changed = True
    while changed and stem:
        changed = False
        for suffix in REPO_FILE_SUFFIXES:
            if stem.endswith(suffix) and len(stem) > len(suffix):
                stem = stem[: -len(suffix)]
                changed = True
    return stem


def _shard_stem_candidates(rel_path: str, stage: str) -> set[str]:
    parts = str(rel_path).replace("\\", "/").split("/")
    candidates = {normalize_repo_stem(rel_path), normalize_repo_stem(parts[-1])}
    stem = normalize_repo_stem(rel_path)
    for suffix in STAGE_SHARD_SUFFIXES.get(stage, ()):
        if stem.endswith(suffix) and len(stem) > len(suffix):
            candidates.add(stem[: -len(suffix)])
    dirs = parts[:-1]
    for index in range(len(dirs)):
        candidates.add(normalize_repo_stem("__".join(dirs[index:])))
        candidates.add(normalize_repo_stem(dirs[index]))
    return {candidate for candidate in candidates if candidate}


def _stage_source_specs(
    stage: str, drive_root: str = DEFAULT_DRIVE_ROOT
) -> tuple[tuple[str, str, str | None], ...]:
    if stage in ("step1", "step2", "step4", "step5", "step6"):
        return ((f"gdrive:{drive_root}/{stage}_output/", f"{stage}_output", None),)
    if stage == "step3":
        return (
            (f"gdrive:{drive_root}/step3_output/prs/", "step3_output/prs", None),
            (f"gdrive:{drive_root}/step3_output/tasks/", "step3_output/tasks", None),
        )
    if stage == "step7":
        return (("gdrive:", "step7_output", STEP7_ROOT_FOLDER_ID),)
    if stage == "eda_cache":
        return ((f"gdrive:{EDA_CACHE_DRIVE_PREFIX}/", "eda_cache", None),)
    if stage == "manifests":
        return ((f"gdrive:{EDA_CACHE_DRIVE_PREFIX}/manifests/", "eda_cache/manifests", None),)
    raise ValueError(f"unknown stage: {stage!r}")


def _rclone_flags(
    transfers: int,
    retries: int,
    checkers: int | None = None,
    fast_list: bool = False,
    size_only: bool = False,
) -> list[str]:
    flags = ["--no-update-modtime", "--transfers", str(transfers), "--retries", str(retries)]
    if checkers is not None:
        flags += ["--checkers", str(checkers)]
    if fast_list:
        flags.append("--fast-list")
    if size_only:
        flags.append("--size-only")
    return flags


def build_stage_commands(
    stages: Sequence[str],
    data_dir: Path,
    drive_root: str = DEFAULT_DRIVE_ROOT,
    repos: Sequence[str] | None = None,
    transfers: int = 4,
    retries: int = 3,
    repo_files: Mapping[str, Sequence[str]] | None = None,
    checkers: int | None = None,
    fast_list: bool = False,
    size_only: bool = False,
) -> list[list[str]]:
    wanted: set[str] | None = None
    if repos:
        wanted = {normalize_repo_stem(repo) for repo in repos}
        wanted.discard("")
    commands: list[list[str]] = []
    for stage in stages:
        specs = _stage_source_specs(stage, drive_root)
        files: list[str] | None = None
        if wanted and stage in PER_REPO_STAGES:
            files = []
            for name in (repo_files or {}).get(stage, ()):
                if _shard_stem_candidates(name, stage) & wanted:
                    files.append(name)
            if not files:
                continue
        if stage == "manifests":
            for name in MANIFEST_NAMES:
                source = f"gdrive:{EDA_CACHE_DRIVE_PREFIX}/manifests/{name}"
                commands.append(
                    ["rclone", "copyto", source, str(data_dir / "eda_cache" / "manifests" / name)]
                    + _rclone_flags(transfers, retries, checkers, False, size_only)
                )
            for name in MANIFEST_NAMES[:3]:
                source = f"gdrive:{EDA_CACHE_DRIVE_PREFIX}/manifests/{name}"
                commands.append(
                    ["rclone", "copyto", source, str(data_dir / name)]
                    + _rclone_flags(transfers, retries, checkers, False, size_only)
                )
            continue
        for source, local_sub, folder_id in specs:
            argv = ["rclone", "copy", source, str(data_dir / local_sub)]
            if folder_id:
                argv.append(f"--drive-root-folder-id={folder_id}")
            if stage == "step5":
                argv += ["--exclude", "step5_output_backup/**"]
            if files:
                include_values: dict[str, None] = {}
                for name in files:
                    value = name
                    if stage == "step3":
                        for tag in ("prs", "tasks"):
                            if value.startswith(tag + "/"):
                                value = value[len(tag) + 1:]
                    include_values.setdefault(value, None)
                for value in include_values:
                    argv += ["--include", value]
            argv += _rclone_flags(transfers, retries, checkers, fast_list, size_only)
            commands.append(argv)
    return commands


def _is_manifest_copyto(command: Sequence[str]) -> bool:
    source_prefix = f"gdrive:{EDA_CACHE_DRIVE_PREFIX}/manifests/"
    return len(command) > 2 and command[1] == "copyto" and command[2].startswith(source_prefix)


def _run_stage_commands(commands: Sequence[Sequence[str]], jobs: int) -> bool:
    jobs = max(1, jobs)
    if jobs == 1 or len(commands) <= 1:
        for command in commands:
            try:
                subprocess.run(command, check=True)
            except (subprocess.CalledProcessError, FileNotFoundError) as exc:
                print(f"rclone failed: {' '.join(command)}\n  {exc}")
                return False
        return True
    failures: list[list[str]] = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(subprocess.run, command, check=True): command for command in commands}
        for future in as_completed(futures):
            command = futures[future]
            try:
                future.result()
            except (subprocess.CalledProcessError, FileNotFoundError) as exc:
                print(f"rclone failed: {' '.join(command)}\n  {exc}")
                failures.append(list(command))
    return not failures


def _verify_manifest_stage(
    data_dir: Path, stage: str, wanted: set[str] | None
) -> list[str]:
    number = stage.replace("step", "")
    candidate_paths = (
        data_dir / f"step{number}_gdrive_manifest.json",
        data_dir / "eda_cache" / "manifests" / f"step{number}_gdrive_manifest.json",
    )
    manifest_path = next((path for path in candidate_paths if path.is_file()), None)
    if manifest_path is None:
        return [
            f"{stage}: local manifest not found (looked for "
            + " and ".join(str(path) for path in candidate_paths)
            + ")"
        ]
    try:
        data = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        return [f"{stage}: cannot read manifest {manifest_path}: {exc}"]
    repos_map = data.get("repos")
    if not isinstance(repos_map, dict):
        return [f"{stage}: manifest {manifest_path} lacks a per-repo 'repos' mapping"]
    problems: list[str] = []
    output_root = data_dir / f"{stage}_output"
    for repo_key in sorted(repos_map):
        if wanted is not None and normalize_repo_stem(repo_key) not in wanted:
            continue
        entry = repos_map[repo_key]
        if not isinstance(entry, dict):
            problems.append(f"{stage}: repo {repo_key!r}: malformed manifest entry")
            continue
        file_name = entry.get("file_name")
        expected = entry.get("size_bytes")
        if not file_name:
            problems.append(f"{stage}: repo {repo_key!r}: manifest entry lacks file_name")
            continue
        local = output_root / str(file_name)
        if not local.is_file():
            problems.append(
                f"{stage}: repo {repo_key!r}: missing {file_name} under data/{stage}_output"
                f" (expected {expected} bytes)"
            )
        elif expected is not None and local.stat().st_size != expected:
            problems.append(
                f"{stage}: repo {repo_key!r}: size mismatch for {file_name}"
                f" (expected {expected}, found {local.stat().st_size})"
            )
    return problems


def verify_downloads(
    data_dir: Path,
    stages: Sequence[str],
    repos: Sequence[str] | None = None,
    list_remote: Callable[[str], list[tuple[str, int]]] | None = None,
) -> list[str]:
    wanted: set[str] | None = None
    if repos:
        wanted = {normalize_repo_stem(repo) for repo in repos}
        wanted.discard("")
    problems: list[str] = []
    for stage in stages:
        try:
            specs = _stage_source_specs(stage)
        except ValueError:
            problems.append(f"{stage}: unknown stage")
            continue
        if stage in MANIFEST_STAGES:
            problems.extend(_verify_manifest_stage(data_dir, stage, wanted))
        if list_remote is None:
            continue
        for source, local_sub, _folder_id in specs:
            try:
                entries = list_remote(source)
            except Exception as exc:
                problems.append(f"{stage}: remote listing failed for {source}: {exc}")
                continue
            local_root = data_dir / local_sub
            for name, size in entries:
                if wanted is not None and not (_shard_stem_candidates(name, stage) & wanted):
                    continue
                local = local_root / name
                if not local.exists():
                    problems.append(
                        f"{stage}: remote file {name!r} missing under data/{local_sub} (source {source})"
                    )
                elif local.stat().st_size != size:
                    problems.append(
                        f"{stage}: remote file {name!r} size mismatch"
                        f" (remote {size}, local {local.stat().st_size}; source {source})"
                    )
    return problems


def _known_stems(data_dir: Path) -> set[str]:
    stems = set(EXAMPLE_STEMS)
    for stage in PER_REPO_STAGES:
        output_dir = data_dir / f"{stage}_output"
        if not output_dir.is_dir():
            continue
        for path in output_dir.rglob("*"):
            if path.is_file():
                stems.update(_shard_stem_candidates(str(path.relative_to(output_dir)), stage))
    for number in (5, 6, 7):
        for manifest_path in (
            data_dir / f"step{number}_gdrive_manifest.json",
            data_dir / "eda_cache" / "manifests" / f"step{number}_gdrive_manifest.json",
        ):
            try:
                data = json.loads(manifest_path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            repos_map = data.get("repos")
            if isinstance(repos_map, dict):
                stems.update(
                    stem for stem in (normalize_repo_stem(key) for key in repos_map) if stem
                )
    return stems


def _rclone_lsjson(
    source: str, drive_root_folder_id: str | None = None
) -> list[tuple[str, int]]:
    argv = ["rclone", "lsjson", "--files-only", "-R", source]
    if drive_root_folder_id:
        argv.append(f"--drive-root-folder-id={drive_root_folder_id}")
    proc = subprocess.run(argv, capture_output=True, text=True, check=True)
    entries = json.loads(proc.stdout or "[]")
    return [
        (str(item["Path"]), int(item.get("Size") or 0))
        for item in entries
        if not item.get("IsDir")
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pull the pipeline's Google Drive outputs into ./data/ with rclone."
    )
    parser.add_argument("--data-dir", default="./data", help="local data directory (default ./data)")
    parser.add_argument(
        "--drive-root",
        default=DEFAULT_DRIVE_ROOT,
        help="Drive folder prefix for step 1-6 sources (default 'Data Science/data')",
    )
    parser.add_argument(
        "--stages", default=",".join(STAGES), help="comma list of stages (default all)"
    )
    parser.add_argument("--repos", default=None, help="comma list of repo stems to filter step3-7")
    parser.add_argument("--transfers", type=int, default=4)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument(
        "--jobs", type=int, default=1, help="number of rclone commands to run in parallel (default 1)"
    )
    parser.add_argument(
        "--checkers", type=int, default=None, help="rclone --checkers value (default: rclone's own)"
    )
    parser.add_argument(
        "--fast-list", action="store_true", help="pass --fast-list to rclone copy commands"
    )
    parser.add_argument(
        "--size-only",
        action="store_true",
        help="pass --size-only so same-size files skip re-download (resume-safe)",
    )
    parser.add_argument("--dry-run", action="store_true", help="print planned rclone commands only")
    parser.add_argument(
        "--verify-only", action="store_true", help="verify existing downloads without copying"
    )
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    stages = [stage.strip() for stage in args.stages.split(",") if stage.strip()]
    invalid = [stage for stage in stages if stage not in STAGES]
    if invalid:
        print(f"unknown stage(s): {', '.join(invalid)}; valid stages: {', '.join(STAGES)}")
        return 2
    seen: dict[str, None] = {}
    stages = [stage for stage in stages if not (stage in seen or seen.setdefault(stage, None))]

    repos: list[str] | None = None
    if args.repos:
        repos = []
        for part in args.repos.split(","):
            stem = normalize_repo_stem(part)
            if stem and stem not in repos:
                repos.append(stem)
        universe = sorted(_known_stems(data_dir))
        unknown = [stem for stem in repos if stem not in set(universe)]
        if unknown:
            for stem in unknown:
                matches = difflib.get_close_matches(stem, universe) or ["(none)"]
                print(f"unknown repo stem {stem!r}; closest matches: {', '.join(matches)}")
            return 2

    if args.verify_only:
        problems = verify_downloads(data_dir, stages, repos)
        if problems:
            for problem in problems:
                print(f"VERIFY MISMATCH: {problem}")
            return 1
        print("verification OK")
        return 0

    if args.dry_run:
        for command in build_stage_commands(
            stages, data_dir, args.drive_root, repos, args.transfers, args.retries, None,
            args.checkers, args.fast_list, args.size_only,
        ):
            print(" ".join(command))
        if repos:
            print(
                "# note: --repos include filters for step3-7 need a live rclone shard listing;"
                " re-run without --dry-run to resolve them"
            )
        return 0

    repo_files: dict[str, list[str]] = {}
    if repos:
        wanted = set(repos)
        for stage in stages:
            if stage not in PER_REPO_STAGES:
                continue
            names: list[str] = []
            for source, _local_sub, folder_id in _stage_source_specs(stage, args.drive_root):
                try:
                    entries = _rclone_lsjson(source, folder_id)
                except (subprocess.CalledProcessError, FileNotFoundError, json.JSONDecodeError) as exc:
                    print(f"rclone lsjson failed for {source}: {exc}")
                    return 1
                names.extend(name for name, _size in entries if _shard_stem_candidates(name, stage) & wanted)
            repo_files[stage] = sorted(dict.fromkeys(names))
            if not repo_files[stage]:
                print(f"note: no {stage} shards match requested repos; skipping {stage}")

    commands = build_stage_commands(
        stages, data_dir, args.drive_root, repos, args.transfers, args.retries, repo_files or None,
        args.checkers, args.fast_list, args.size_only,
    )
    if args.jobs > 1:
        stage_commands = [command for command in commands if not _is_manifest_copyto(command)]
        manifests_commands = [command for command in commands if _is_manifest_copyto(command)]
        # manifest copytos write under data/eda_cache/manifests/, which the eda_cache
        # stage copy also populates: run them strictly after all stage copies
        if not _run_stage_commands(stage_commands, args.jobs):
            return 1
        if not _run_stage_commands(manifests_commands, args.jobs):
            return 1
    elif not _run_stage_commands(commands, args.jobs):
        return 1

    def real_lister(source: str) -> list[tuple[str, int]]:
        resolved = source
        default_prefix = f"gdrive:{DEFAULT_DRIVE_ROOT}"
        if args.drive_root != DEFAULT_DRIVE_ROOT and resolved.startswith(default_prefix):
            resolved = "gdrive:" + args.drive_root + resolved[len(default_prefix):]
        folder_id = STEP7_ROOT_FOLDER_ID if resolved == "gdrive:" else None
        return _rclone_lsjson(resolved, folder_id)

    try:
        problems = verify_downloads(data_dir, stages, repos, list_remote=real_lister)
    except (subprocess.CalledProcessError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"remote verification listing failed: {exc}")
        return 1
    if problems:
        for problem in problems:
            print(f"VERIFY MISMATCH: {problem}")
        return 1

    if "manifests" not in stages:
        for command in build_stage_commands(
            ["manifests"], data_dir, args.drive_root, None, args.transfers, args.retries, None,
            args.checkers, args.fast_list, args.size_only,
        ):
            try:
                subprocess.run(command, check=True)
            except (subprocess.CalledProcessError, FileNotFoundError) as exc:
                print(f"manifest re-copy failed: {' '.join(command)}\n  {exc}")
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
