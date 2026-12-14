"""
NaiveRAG Practical Lab 02 — Structure-Preserving Loaders (Runnable)
===================================================================
Runnable companion to 02-loaders-lab.md (in-memory sample files, zero external deps).

Subgoals:
  1. Parse Markdown headings into hierarchical section records (`heading_path`)
  2. Parse structured JSON QA records into typed Section objects
  3. Assert metadata preservation across formats for downstream retrieval

Run: uv run python learn/naiverag/practical/lab02_loaders.py
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from learn._common import print_primm_header

SAMPLE_MD = """\
# Runbook RB-2001: Database Pool Recovery

## Immediate Mitigation
Terminate active PostgreSQL queries exceeding 30s and cap pool size to 10.

### Verification Metric
Watch hikaricp_connections_pending drop to 0.
"""

SAMPLE_JSON = json.dumps(
    [
        {"question": "What triggers RB-2001?", "answer": "HikariCP pending connections > 20"},
        {"question": "Which service rolled back?", "answer": "customer-api v4.18.2 -> v4.18.1"},
    ]
)


@dataclass
class Section:
    text: str
    heading_path: str
    kind: str
    source_format: str


def load_markdown(raw: str) -> list[Section]:
    stack: list[tuple[int, str]] = []
    sections: list[Section] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            path = " > ".join(h for _, h in stack) or "root"
            sections.append(Section(" ".join(buf).strip(), path, "paragraph", "text/markdown"))
            buf.clear()

    for line in raw.splitlines():
        s = line.strip()
        if s.startswith("#"):
            flush()
            level = len(s) - len(s.lstrip("#"))
            title = s.lstrip("# ").strip()
            stack = [item for item in stack if item[0] < level]
            stack.append((level, title))
        elif s:
            buf.append(s)
    flush()
    return sections


def load_json_qa(raw: str) -> list[Section]:
    items = json.loads(raw)
    return [
        Section(
            text=f"Q: {row['question']} A: {row['answer']}",
            heading_path=f"faq[{idx}]",
            kind="qa_pair",
            source_format="application/json",
        )
        for idx, row in enumerate(items)
    ]


def run_lab() -> None:
    md_sections = load_markdown(SAMPLE_MD)
    json_sections = load_json_qa(SAMPLE_JSON)

    print("Markdown sections:")
    for s in md_sections:
        print(f"  path={s.heading_path!r} | text={s.text}")
    print("\nJSON sections:")
    for s in json_sections:
        print(f"  path={s.heading_path!r} | text={s.text}")

    assert len(md_sections) == 2
    assert md_sections[1].heading_path.endswith("Immediate Mitigation > Verification Metric")
    assert len(json_sections) == 2
    assert json_sections[0].kind == "qa_pair"
    print("\n[PASS] lab02_loaders assertions passed.")


if __name__ == "__main__":
    print_primm_header(
        title="NaiveRAG Lab 02 — Structure-Aware Document Loaders",
        subgoals=[
            "Track heading hierarchy stack while parsing Markdown",
            "Normalize heterogeneous JSON QA items into uniform Section records",
            "Verify structural metadata stays attached before chunking",
        ],
        predict_questions=[
            "Why does preserving `heading_path` improve precision on section-specific queries?",
            "What happens when you revert from ### Verification Metric back to ## Next Section?",
        ],
    )
    run_lab()
