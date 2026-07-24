#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Tuple

THIS_FILE = Path(__file__).resolve()
if __package__ in {None, ""}:
    REPO_ROOT = THIS_FILE.parents[2]
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from localization_bench.dataset_layout import DEFAULT_ISSUELOC_BENCH_DATASET_ROOT, SPLIT_DATASET_DIRS
else:
    from ..dataset_layout import DEFAULT_ISSUELOC_BENCH_DATASET_ROOT, SPLIT_DATASET_DIRS

SHOW_WARN = False
_WIN_PATH_LIMIT = 240

_REPO_LOCKS: dict[str, threading.Lock] = {}
_REPO_LOCKS_GUARD = threading.Lock()


def _warn(message: str) -> None:
    if SHOW_WARN:
        print(f"[WARN] {message}")


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            payload = json.loads(line)
            if isinstance(payload, dict):
                rows.append(payload)
    return rows


def _safe_pr_number(value: Any) -> Optional[int]:
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _parse_splits(raw: str) -> List[str]:
    out: List[str] = []
    for chunk in str(raw or "").split(","):
        split = chunk.strip()
        if not split:
            continue
        if split not in SPLIT_DATASET_DIRS:
            raise ValueError(
                f"Unsupported split '{split}'. Allowed: {', '.join(sorted(SPLIT_DATASET_DIRS))}"
            )
        out.append(split)
    if not out:
        raise ValueError("No splits selected")
    return out


def _is_path_too_long(path: Path) -> bool:
    if os.name != "nt":
        return False
    try:
        resolved = path.resolve()
        return len(str(resolved)) >= _WIN_PATH_LIMIT
    except OSError:
        return len(str(path)) >= _WIN_PATH_LIMIT


def _safe_join_snapshot_path(base_dir: Path, relative_posix_path: str) -> Optional[Path]:
    rel = PurePosixPath(relative_posix_path)
    if rel.is_absolute() or ".." in rel.parts:
        return None
    return base_dir / Path(*rel.parts)


def _run_git(args: List[str], cwd: Path, timeout: Optional[int]) -> Optional[str]:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        _warn(f"git {' '.join(args)} timed out after {timeout}s")
        return None

    if result.returncode != 0:
        message = result.stderr.strip() or result.stdout.strip()
        _warn(f"git {' '.join(args)} failed: {message}")
        return None
    return result.stdout


def _get_repo_lock(repo_key: str) -> threading.Lock:
    with _REPO_LOCKS_GUARD:
        lock = _REPO_LOCKS.get(repo_key)
        if lock is None:
            lock = threading.Lock()
            _REPO_LOCKS[repo_key] = lock
        return lock


def _ensure_repo(
    *,
    owner: str,
    repo: str,
    git_cache_root: Path,
    git_timeout: Optional[int],
) -> Optional[Path]:
    git_cache_root = git_cache_root.resolve()
    repo_dir = git_cache_root / f"{owner}__{repo}"

    if repo_dir.exists():
        if (repo_dir / ".git").exists():
            return repo_dir
        _warn(f"{repo_dir} exists but is not a git repo; re-cloning")
        try:
            shutil.rmtree(repo_dir)
        except OSError as exc:
            _warn(f"failed to remove broken repo cache {repo_dir}: {exc}")
            return None

    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    remote = f"https://github.com/{owner}/{repo}.git"
    out = _run_git(["clone", "--no-checkout", remote, str(repo_dir)], cwd=git_cache_root, timeout=git_timeout)
    if out is None:
        return None
    return repo_dir


def _fetch_commit(repo_dir: Path, commit_sha: str, git_timeout: Optional[int]) -> bool:
    out = _run_git(["fetch", "--depth=2", "origin", commit_sha], cwd=repo_dir, timeout=git_timeout)
    return out is not None


def _get_parent_sha(repo_dir: Path, commit_sha: str, git_timeout: Optional[int]) -> Optional[str]:
    out = _run_git(["rev-parse", f"{commit_sha}^"], cwd=repo_dir, timeout=git_timeout)
    return out.strip() if out else None


def _get_tree_sha(repo_dir: Path, tree_source_sha: str, git_timeout: Optional[int]) -> Optional[str]:
    out = _run_git(["rev-parse", f"{tree_source_sha}^{{tree}}"], cwd=repo_dir, timeout=git_timeout)
    return out.strip() if out else None


def _build_tree_paths(repo_dir: Path, tree_source_sha: str, git_timeout: Optional[int]) -> Optional[List[str]]:
    out = _run_git(["ls-tree", "-r", "--name-only", "--full-tree", tree_source_sha], cwd=repo_dir, timeout=git_timeout)
    if out is None:
        return None
    paths: List[str] = []
    for line in out.splitlines():
        p = line.strip()
        if p:
            paths.append(p)
    return paths


def _extract_snapshot(
    *,
    repo_dir: Path,
    tree_source_sha: str,
    snapshot_dir: Path,
    git_timeout: Optional[int],
    context: str,
) -> bool:
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        ["git", "-C", str(repo_dir), "archive", tree_source_sha],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    if not proc.stdout:
        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        _warn(f"git archive failed for {context}: {err.strip()}")
        return False

    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
            for member in tar:
                if not isinstance(member, tarfile.TarInfo):
                    continue

                target_path = _safe_join_snapshot_path(snapshot_dir, member.name)
                if target_path is None:
                    continue

                if _is_path_too_long(target_path):
                    continue

                if member.isdir():
                    try:
                        target_path.mkdir(parents=True, exist_ok=True)
                    except OSError as exc:
                        _warn(f"failed to create snapshot dir {target_path}: {exc}")
                    continue

                if not member.isfile():
                    continue

                try:
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                except OSError as exc:
                    _warn(f"failed to create parent dir for {target_path}: {exc}")
                    continue

                try:
                    src = tar.extractfile(member)
                except Exception as exc:  # noqa: BLE001
                    _warn(f"failed to read archive member {member.name}: {exc}")
                    continue

                if src is None:
                    continue

                try:
                    with target_path.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                except OSError as exc:
                    _warn(f"failed to write snapshot file {target_path}: {exc}")
    except Exception as exc:  # noqa: BLE001
        _warn(f"failed to extract snapshot for {context}: {exc}")
        return False

    try:
        rc = proc.wait(timeout=git_timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        _warn(f"git archive timed out for {context} @ {tree_source_sha}")
        return False

    if rc != 0:
        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        _warn(f"git archive failed for {context}: {err.strip()}")
        return False

    return True


def _instances_for_split(labels_path: Path) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    rows = _read_jsonl(labels_path)
    stats: Dict[str, int] = defaultdict(int)
    stats["label_rows"] = len(rows)

    dedup: Dict[Tuple[str, str, int], Dict[str, Any]] = {}

    for row in rows:
        repo = row.get("repo")
        pr_number = _safe_pr_number(row.get("pr_number"))
        commit_sha = str(row.get("commit_sha") or "").strip()
        instance_id = str(row.get("instance_id") or "").strip()

        if not isinstance(repo, str) or "/" not in repo or pr_number is None or not commit_sha:
            stats["rows_invalid_identity"] += 1
            continue

        owner, name = repo.split("/", 1)
        key = (owner, name, pr_number)
        if key in dedup:
            if dedup[key].get("commit_sha") != commit_sha:
                stats["rows_conflicting_commit_sha"] += 1
            continue

        dedup[key] = {
            "owner": owner,
            "name": name,
            "repo": repo,
            "pr_number": pr_number,
            "commit_sha": commit_sha,
            "instance_id": instance_id,
        }

    stats["instances_unique"] = len(dedup)
    return list(dedup.values()), dict(sorted(stats.items()))


def _write_tree_paths_json(
    *,
    path: Path,
    tree_sha: str,
    tree_source_commit_sha: str,
    commit_sha: str,
    parent_commit_sha: Optional[str],
    paths: List[str],
) -> None:
    payload = {
        "tree_sha": tree_sha,
        "tree_source_commit_sha": tree_source_commit_sha,
        "commit_sha": commit_sha,
        "parent_commit_sha": parent_commit_sha,
        "truncated": False,
        "paths": paths,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build issueloc-bench-dataset split folders from issueloc_bench_manifest labels, "
            "materializing only tree_paths.json and snapshot/."
        )
    )
    parser.add_argument(
        "--manifest-root",
        "--out-root",
        dest="out_root",
        type=Path,
        default=Path("issueloc_bench_manifest"),
        help="Path to the localization manifest root (tasks/labels).",
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_ISSUELOC_BENCH_DATASET_ROOT)
    parser.add_argument("--splits", default="test,transformed_swe_bench")
    parser.add_argument("--git-cache-root", type=Path, default=Path("localization_bench/.repos_cache"))
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--git-timeout", type=int, default=600)
    parser.add_argument("--clean-target", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--show-warn", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Optional per-split instance cap.")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    global SHOW_WARN
    SHOW_WARN = bool(args.show_warn)

    out_root = args.out_root.resolve()
    dataset_root = args.dataset_root.resolve()
    git_cache_root = args.git_cache_root.resolve()
    splits = _parse_splits(args.splits)

    if args.workers <= 0:
        args.workers = 1

    if not out_root.exists() or not out_root.is_dir():
        raise FileNotFoundError(f"out root not found: {out_root}")

    if not args.dry_run:
        dataset_root.mkdir(parents=True, exist_ok=True)
        git_cache_root.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    total_stats: Dict[str, Dict[str, int]] = {}

    print(f"[build-issueloc-bench-dataset] mode={'DRY-RUN' if args.dry_run else 'APPLY'}")
    print(f"[build-issueloc-bench-dataset] out_root={out_root}")
    print(f"[build-issueloc-bench-dataset] dataset_root={dataset_root}")
    print(f"[build-issueloc-bench-dataset] git_cache_root={git_cache_root}")
    print(f"[build-issueloc-bench-dataset] splits={','.join(splits)}")

    for split in splits:
        labels_path = out_root / "labels" / f"{split}.jsonl"
        if not labels_path.exists():
            raise FileNotFoundError(f"labels file not found: {labels_path}")

        split_dir = dataset_root / SPLIT_DATASET_DIRS[split]
        split_stats: Dict[str, int] = defaultdict(int)

        if args.clean_target and split_dir.exists():
            split_stats["target_split_removed_before_build"] += 1
            if not args.dry_run:
                shutil.rmtree(split_dir)

        instances, parse_stats = _instances_for_split(labels_path)
        for key, value in parse_stats.items():
            split_stats[key] += value

        if args.limit is not None:
            instances = instances[: max(0, int(args.limit))]
            split_stats["instances_after_limit"] = len(instances)

        def _process_instance(inst: Dict[str, Any]) -> Tuple[str, str]:
            owner = inst["owner"]
            name = inst["name"]
            pr_number = int(inst["pr_number"])
            commit_sha = str(inst["commit_sha"])

            pr_dir = split_dir / f"{owner}__{name}" / f"pr_{pr_number}"
            tree_paths_path = pr_dir / "tree_paths.json"
            snapshot_dir = pr_dir / "snapshot"
            context = f"{split}/{owner}/{name}/pr_{pr_number}"

            if not args.overwrite and tree_paths_path.exists() and snapshot_dir.exists():
                return "skipped_existing", context

            if args.dry_run:
                return "planned", context

            repo_lock = _get_repo_lock(f"{owner}/{name}")
            with repo_lock:
                repo_dir = _ensure_repo(
                    owner=owner,
                    repo=name,
                    git_cache_root=git_cache_root,
                    git_timeout=args.git_timeout,
                )
                if repo_dir is None:
                    return "error_clone", context
                if not _fetch_commit(repo_dir, commit_sha, args.git_timeout):
                    return "error_fetch", context

                parent_sha = _get_parent_sha(repo_dir, commit_sha, args.git_timeout)
                tree_source_sha = parent_sha or commit_sha

                tree_sha = _get_tree_sha(repo_dir, tree_source_sha, args.git_timeout)
                if not tree_sha:
                    return "error_tree_sha", context

                paths = _build_tree_paths(repo_dir, tree_source_sha, args.git_timeout)
                if paths is None:
                    return "error_tree_paths", context

                _write_tree_paths_json(
                    path=tree_paths_path,
                    tree_sha=tree_sha,
                    tree_source_commit_sha=tree_source_sha,
                    commit_sha=commit_sha,
                    parent_commit_sha=parent_sha,
                    paths=paths,
                )

                if args.overwrite and snapshot_dir.exists():
                    shutil.rmtree(snapshot_dir)

                if not snapshot_dir.exists() or args.overwrite:
                    ok = _extract_snapshot(
                        repo_dir=repo_dir,
                        tree_source_sha=tree_source_sha,
                        snapshot_dir=snapshot_dir,
                        git_timeout=args.git_timeout,
                        context=context,
                    )
                    if not ok:
                        return "error_snapshot", context

            return "materialized", context

        workers = min(args.workers, max(1, len(instances)))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_process_instance, inst) for inst in instances]
            for fut in as_completed(futures):
                status, context = fut.result()
                split_stats[status] += 1
                if status.startswith("error"):
                    _warn(f"{status}: {context}")

        split_stats["instances_selected"] = len(instances)
        total_stats[split] = dict(sorted(split_stats.items()))

        print(f"[build-issueloc-bench-dataset] split={split}")
        for key, value in total_stats[split].items():
            print(f"  - {key}: {value}")

    elapsed = round(time.perf_counter() - started, 3)
    print(f"[build-issueloc-bench-dataset] done elapsed_seconds={elapsed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
