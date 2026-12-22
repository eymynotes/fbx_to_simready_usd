"""Shared pytest fixtures. Run with: py -3.10 -m pytest -v"""
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

SCHEMA_PATH = ROOT / "schemas" / "fbx_ingest_audit.schema.json"
DEFAULT_SAMPLES = Path(os.environ.get("FBX_SAMPLES", Path(__file__).resolve().parent.parent / "samples"))


@pytest.fixture(scope="session")
def fbx_module():
    """The FBX SDK module, or skip the test if it is not importable."""
    try:
        import fbx  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"FBX SDK not importable with this interpreter: {exc}")
    return fbx


@pytest.fixture(scope="session")
def samples_dir():
    """Folder with real sample FBX files (override with FBX_SAMPLES_DIR)."""
    d = Path(os.environ.get("FBX_SAMPLES_DIR", DEFAULT_SAMPLES))
    if not d.is_dir() or not any(p.suffix.lower() == ".fbx" for p in d.iterdir()):
        pytest.skip(f"No sample FBX files in {d}")
    return d


@pytest.fixture(scope="session")
def validate_schema():
    """Validator function; skips if jsonschema is not installed."""
    try:
        import jsonschema
    except ImportError:
        pytest.skip("jsonschema not installed (pip install jsonschema)")
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    def _validate(report):
        """Validate a report dict against the JSON Schema."""
        import fbx_ingest_audit as fa
        jsonschema.validate(json.loads(json.dumps(fa.sanitize_json(report))), schema)
    return _validate
