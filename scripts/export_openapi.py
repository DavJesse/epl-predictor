"""Export FastAPI's OpenAPI 3.1 schema deterministically to docs/api.yml."""

from __future__ import annotations

import os
import sys

import yaml

# Ensure repository root is importable when run as a script
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.web.app import create_app  # noqa: E402


def export_openapi(output_path: str | None = None) -> str:
    """Serialize FastAPI's live OpenAPI schema to YAML."""
    target = output_path or os.path.join(REPO_ROOT, "docs", "api.yml")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    app = create_app(frontend_dist_dir="__nonexistent__")
    schema = app.openapi()
    with open(target, "w", encoding="utf-8") as f:
        yaml.safe_dump(schema, f, sort_keys=False, allow_unicode=False)
    return target


if __name__ == "__main__":
    path = export_openapi()
    print(f"Exported OpenAPI specification to {path}")
