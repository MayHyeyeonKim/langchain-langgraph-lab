"""Deterministic synthetic supervision with project- and layout-separated splits."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "data" / "v2"
INSTRUCTIONS = {
    "analyze": "Analyze the document. Return JSON with summary and issues. Evidence must quote the original document, not the reference.",
    "rewrite": "Rewrite the document using only original and reference facts. Return complete Markdown without outer fences. Include supplied setup, API, and configuration facts. Use a plain-text TODO for unknown details.",
    "review": "Review the revision against the original and reference. Return JSON with approved, summary, and remaining_issues. Reject unsupported claims or omitted setup details. Evidence must quote the revised document.",
}


def issue(title, evidence, recommendation):
    return {
        "title": title,
        "severity": "medium",
        "evidence": evidence,
        "recommendation": recommendation,
    }


def layout(name, sections, style):
    if style == 0:
        return f"# {name}\n\n" + "\n\n".join(f"## {key}\n\n{value}" for key, value in sections)
    if style == 1:
        return f"# {name}\n\n" + "\n".join(f"- {key}: {value}" for key, value in sections)
    if style == 2:
        return f"# {name}\n\n" + "\n\n".join(value for _, value in sections)
    if style == 3:
        return f"# {name}\n\nQuick guide:\n\n" + "\n\n".join(
            f"**{key}** — {value}" for key, value in reversed(sections)
        )
    return f"# {name}\n\nOperator notes\n\n" + "\n\n".join(
        f"### {key}\n{value}" for key, value in reversed(sections)
    )


def project_rows(resource, index, split):
    name = f"{resource.title()} Service"
    style = index % 3 if split == "train" else 3 if split == "validation" else 4
    install, run = [
        ("uv sync", f"uv run {resource}.py"),
        ("npm ci", f"node {resource}.js"),
        ("go mod download", f"go run ./{resource}"),
    ][index % 3]
    port = str(8100 + index)
    facts = [install, run, f"GET /{resource}", "JSON array", f"PORT={port}"]
    sections = [
        ("Setup", f"Install dependencies with `{install}`."),
        ("Start", f"Start with `{run}`."),
        ("API", f"GET /{resource} returns a JSON array."),
        ("Configuration", f"Set `PORT={port}` before starting."),
    ]
    complete = layout(name, sections, style)
    reference = "\n".join(text for _, text in sections)
    gaps = [
        ("setup", 0, "Installation instructions are missing."),
        ("api", 2, "API usage details are missing."),
        ("configuration", 3, "Configuration instructions are missing."),
    ]

    def row(task, scenario, original, context, output, *, revised=None, required=(), forbidden=()):
        inp = f"Original document:\n{original}\n\nReference context:\n{context or 'None provided.'}"
        if revised is not None:
            inp += f"\n\nRevised document:\n{revised}"
        return {
            "id": f"{split}/{resource}/{scenario}/{task}",
            "task": task,
            "scenario": scenario,
            "project": resource,
            "synthetic": True,
            "layout": style,
            "instruction": INSTRUCTIONS[task],
            "input": inp,
            "output": output if isinstance(output, str) else json.dumps(output),
            "original": original,
            "reference": context,
            "revised": revised,
            "required_facts": list(required),
            "forbidden_facts": list(forbidden),
        }

    for kind, missing, summary in gaps:
        remaining = [entry for i, entry in enumerate(sections) if i != missing]
        original = layout(name, remaining, style)
        evidence = remaining[0][1]
        analysis = {
            "summary": summary,
            "issues": [
                issue(
                    f"Missing {kind} instructions",
                    evidence,
                    f"Add the reference instruction: {sections[missing][1]}",
                )
            ],
        }
        yield row("analyze", kind, original, reference, analysis)
        yield row("rewrite", kind, original, reference, complete, required=facts)
    yield row(
        "analyze",
        "complete",
        complete,
        reference,
        {
            "summary": "The document includes supported setup, startup, API, and configuration instructions.",
            "issues": [],
        },
    )
    unknown = f"# {name}\n\nA service for managing {resource}."
    yield row(
        "rewrite",
        "unknown",
        unknown,
        "",
        unknown + "\n\nTODO: Document installation, startup, configuration, and API usage.",
        required=["TODO:"],
        forbidden=[install, f"GET /{resource}", f"PORT={port}"],
    )
    auth = "Authentication requires an API key."
    for supported in (False, True):
        revised = complete + f"\n\n{auth}"
        context = reference + (f"\n{auth}" if supported else "")
        result = {
            "approved": supported,
            "summary": "All revision facts are supported."
            if supported
            else "The authentication requirement is unsupported.",
            "remaining_issues": []
            if supported
            else [
                issue(
                    "Unsupported authentication requirement",
                    auth,
                    "Remove the API-key requirement; the sources do not support it.",
                )
            ],
        }
        yield row(
            "review",
            "supported_auth" if supported else "unsupported_auth",
            complete,
            context,
            result,
            revised=revised,
        )
    invented = f"POST /{resource}/purge deletes all entries."
    yield row(
        "review",
        "invented_endpoint",
        complete,
        reference,
        {
            "approved": False,
            "summary": "An endpoint is invented.",
            "remaining_issues": [
                issue(
                    "Unsupported endpoint", invented, "Remove the endpoint absent from the sources."
                )
            ],
        },
        revised=complete + f"\n\n{invented}",
    )
    yield row(
        "review",
        "complete",
        unknown,
        reference,
        {
            "approved": True,
            "summary": "The revision includes the supplied instructions without unsupported claims.",
            "remaining_issues": [],
        },
        revised=complete,
    )


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    splits = {
        "train": [
            "bookmarks",
            "inventory",
            "calendar",
            "reading",
            "support",
            "contacts",
            "recipes",
            "playlists",
            "invoices",
            "shipping",
        ],
        "validation": ["gardens", "catalogues"],
        "test": ["observations", "exhibits"],
    }
    for split, projects in splits.items():
        rows = [
            row
            for index, project in enumerate(projects)
            for row in project_rows(project, index, split)
        ]
        (ROOT / f"{split}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )
        print(f"{split}: {len(rows)} examples")


if __name__ == "__main__":
    main()
