#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple


SUPPORTED_SPLITS = {"test", "transformed_swe_bench"}
DEFAULT_AGENT_WORKERS = 20


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if isinstance(payload, dict):
                rows.append(payload)
    return rows


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if isinstance(payload, dict):
                yield payload


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=True, indent=2)


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=True))
            fh.write("\n")


def safe_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def issue_variants(issue_payload: Dict[str, Any]) -> Dict[str, str]:
    issue = issue_payload.get("issue") or {}
    comments = issue_payload.get("comments") or []

    title = safe_text(issue.get("title"))
    body = safe_text(issue.get("body"))

    def _base() -> str:
        chunks = []
        if title:
            chunks.append(f"Title: {title}")
        if body:
            chunks.append(f"Body:\n{body}")
        return "\n\n".join(chunks).strip()

    base = _base()

    comment_lines: List[str] = []
    for idx, c in enumerate(comments, 1):
        if not isinstance(c, dict):
            continue
        text = safe_text(c.get("body"))
        if not text:
            continue
        comment_lines.append(f"Comment {idx}:\n{text}")
    comments_block = "\n\n".join(comment_lines).strip()

    issue_plus_comments = base
    if comments_block:
        issue_plus_comments = (issue_plus_comments + "\n\nIssue comments:\n" + comments_block).strip()

    return {
        "raw_issue": base,
        "comments_only": comments_block,
        "issue_plus_comments": issue_plus_comments,
    }


def build_instance_id(repo: str, pr_number: int, commit_sha: str) -> str:
    digest = hashlib.sha1(f"{repo}:{pr_number}:{commit_sha}".encode("utf-8")).hexdigest()[:12]
    return f"{repo.replace('/', '__')}__pr{pr_number}__{digest}"


def iter_rows_by_split(rows: Iterable[Dict[str, Any]]) -> Iterator[Tuple[str, Dict[str, Any]]]:
    for row in rows:
        split = row.get("split")
        if split not in SUPPORTED_SPLITS:
            continue
        yield str(split), row
