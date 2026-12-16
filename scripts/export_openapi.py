"""Export FastAPI's schema deterministically as OpenAPI 3.0.3 to docs/api.yml.

OpenAPI 3.0.3 provides universal compatibility with VS Code Swagger/OpenAPI preview
extensions, Postman, Insomnia, and Swagger UI v3/v4/v5.
"""

from __future__ import annotations

import copy
import os
import sys
from typing import Any

from fastapi import FastAPI
import yaml

# Ensure repository root is importable when run as a script
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.web.app import create_app  # noqa: E402


def _downgrade_node_to_30(node: Any) -> Any:
    """Recursively convert JSON Schema 2020-12 (OpenAPI 3.1) constructs to OpenAPI 3.0.3."""
    if isinstance(node, list):
        return [_downgrade_node_to_30(item) for item in node]

    if not isinstance(node, dict):
        return node

    out: dict[str, Any] = {k: _downgrade_node_to_30(v) for k, v in node.items()}

    # 1. const -> enum: [val]
    if "const" in out:
        val = out.pop("const")
        out["enum"] = [val]

    # 2. Numeric exclusiveMinimum / exclusiveMaximum -> minimum + boolean flag
    if "exclusiveMinimum" in out and not isinstance(out["exclusiveMinimum"], bool):
        out["minimum"] = out.pop("exclusiveMinimum")
        out["exclusiveMinimum"] = True

    if "exclusiveMaximum" in out and not isinstance(out["exclusiveMaximum"], bool):
        out["maximum"] = out.pop("exclusiveMaximum")
        out["exclusiveMaximum"] = True

    # 3. Schema-level `examples: [...]` list -> singular `example`
    if "examples" in out and isinstance(out["examples"], list) and out["examples"]:
        out["example"] = out.pop("examples")[0]

    # 4. anyOf with {type: "null"} -> nullable: true
    if "anyOf" in out and isinstance(out["anyOf"], list):
        non_null = [
            branch
            for branch in out["anyOf"]
            if not (isinstance(branch, dict) and branch == {"type": "null"})
        ]
        had_null = len(non_null) < len(out["anyOf"])
        if had_null:
            out.pop("anyOf")
            if len(non_null) == 1 and isinstance(non_null[0], dict):
                branch = non_null[0]
                if "$ref" in branch and len(branch) == 1:
                    # OpenAPI 3.0.3 does not allow sibling properties alongside $ref
                    out["allOf"] = [branch]
                else:
                    for bk, bv in branch.items():
                        out.setdefault(bk, bv)
            else:
                out["anyOf"] = non_null
            out["nullable"] = True

    return out


def build_openapi_30_schema(app: FastAPI | None = None) -> dict[str, Any]:
    """Generate a strict OpenAPI 3.0.3 dictionary from the FastAPI application."""
    target_app = app or create_app(frontend_dist_dir="__nonexistent__")
    raw = copy.deepcopy(target_app.openapi())
    converted = _downgrade_node_to_30(raw)
    converted["openapi"] = "3.0.3"
    converted.setdefault(
        "servers",
        [{"url": "http://127.0.0.1:8000", "description": "Local FastAPI server"}],
    )
    return converted


def export_openapi(output_path: str | None = None) -> str:
    """Serialize the OpenAPI 3.0.3 schema to YAML."""
    target = output_path or os.path.join(REPO_ROOT, "docs", "api.yml")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    schema = build_openapi_30_schema()
    with open(target, "w", encoding="utf-8") as f:
        yaml.safe_dump(schema, f, sort_keys=False, allow_unicode=False)
    return target


if __name__ == "__main__":
    path = export_openapi()
    print(f"Exported OpenAPI 3.0.3 specification to {path}")
