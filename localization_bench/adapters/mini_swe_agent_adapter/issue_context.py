from __future__ import annotations

from typing import Any, Dict, Tuple


def default_agent_prompt(issue_title: str, issue_body: str, issue_comments: str) -> str:
    return (
        f"Issue title:\n{issue_title or '(empty)'}\n---------------\n"
        f"Issue body:\n{issue_body or '(empty)'}\n---------------\n"
        f"Issue comments:\n{issue_comments or '(none)'}\n---------------\n"
        "Locate all repository files that likely need to be changed to fix this issue.\n\n"
    )


def issue_prompt_blocks(row: Dict[str, Any], issue_mode: str) -> Tuple[str, str, str]:
    title = str(row.get("issue_title") or "")
    issue_text = str(row.get("issue_text") or "")
    body = str(row.get("issue_body") or "") or issue_text
    comments = str(row.get("issue_comments") or "")

    if issue_mode == "title_body":
        return title, body, ""

    if issue_mode == "title_body_comments":
        return title, body, comments

    raise ValueError(f"Unsupported issue_mode: {issue_mode}")
