"""Build deterministic synthetic examples, split by fictional project."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "data"


def build(name, resource):
    command = f"python {resource}.py"
    install = "pip install -r requirements.txt"
    document = f"# {name}\n\nRun `{command}`.\n\nThe API manages {resource}."
    reference = (
        f"Install with `{install}`. Start with `{command}`. GET /{resource} returns a JSON array."
    )
    revised = f"# {name}\n\n## Installation\n\n`{install}`\n\n## Run\n\n`{command}`\n\n## API\n\nGET /{resource} returns a JSON array."
    issue = {
        "title": "Missing installation instructions",
        "severity": "medium",
        "evidence": f"Run `{command}`.",
        "recommendation": f"Add `{install}` from the reference before running the service.",
    }
    analysis = {
        "summary": "Installation and endpoint details are missing.",
        "issues": [
            issue,
            {
                "title": "Missing endpoint details",
                "severity": "medium",
                "evidence": f"The API manages {resource}.",
                "recommendation": f"Document GET /{resource} and its JSON array response from the reference.",
            },
        ],
    }
    common = f"Original document:\n{document}\n\nReference context:\n{reference}"
    rows = [
        (
            "Analyze the document. Return JSON with summary and issues. Evidence must quote the original document, not the reference.",
            common,
            json.dumps(analysis),
        ),
        (
            "Rewrite the document using only original and reference facts. Return complete Markdown without outer fences.",
            common,
            revised,
        ),
        (
            "Review the revision against the original and reference. Return JSON with approved, summary, and remaining_issues.",
            common + f"\n\nRevised document:\n{revised}",
            json.dumps(
                {
                    "approved": True,
                    "summary": "The revision includes setup and API details supported by the reference.",
                    "remaining_issues": [],
                }
            ),
        ),
        (
            "Review the revision against the original and reference. Return JSON with approved, summary, and remaining_issues.",
            common + f"\n\nRevised document:\n{revised}\n\nAuthentication requires an API key.",
            json.dumps(
                {
                    "approved": False,
                    "summary": "The revision adds unsupported authentication requirements.",
                    "remaining_issues": [
                        {
                            "title": "Unsupported authentication requirement",
                            "severity": "high",
                            "evidence": "Authentication requires an API key.",
                            "recommendation": "Remove the authentication claim because neither source supports it.",
                        }
                    ],
                }
            ),
        ),
        (
            "Analyze the document. Return JSON with summary and issues. Evidence must quote the original document, not the reference.",
            f"Original document:\n{revised}\n\nReference context:\n{reference}",
            json.dumps(
                {
                    "summary": "The document includes supported installation, run, and endpoint instructions.",
                    "issues": [],
                }
            ),
        ),
        (
            "Rewrite the document using only supplied facts. Use a plain-text TODO for missing details; never invent commands or endpoints.",
            f"Original document:\n# {name}\n\nThe API manages {resource}.\n\nReference context:\nNone provided.",
            f"# {name}\n\nThe API manages {resource}.\n\nTODO: Document installation and startup instructions.\n\nTODO: Document API endpoints and request and response formats.",
        ),
    ]
    for instruction, inp, output in rows:
        yield {
            "instruction": instruction,
            "input": inp,
            "output": output,
            "project": resource,
            "synthetic": True,
        }


def main():
    splits = {
        "train": [
            ("Bookmarks API", "bookmarks"),
            ("Inventory API", "items"),
            ("Calendar API", "events"),
            ("Reading API", "books"),
            ("Support API", "tickets"),
            ("Contacts API", "contacts"),
            ("Recipe API", "recipes"),
            ("Playlist API", "tracks"),
        ],
        "eval": [("Weather Archive API", "observations"), ("Museum API", "exhibits")],
    }
    for split, projects in splits.items():
        rows = [row for name, resource in projects for row in build(name, resource)]
        (ROOT / f"mock_{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        print(f"{split}: {len(rows)} synthetic examples from {len(projects)} projects")


if __name__ == "__main__":
    main()
