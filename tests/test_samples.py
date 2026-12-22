"""Run the audit on real sample FBX files. Skipped if the SDK or samples are missing.

Sample folder defaults to exercise\\wk1\\sources; override with the FBX_SAMPLES_DIR environment variable.
"""
import hashlib
from pathlib import Path

import fbx_ingest_audit as fa


def test_every_sample_audits_cleanly(fbx_module, samples_dir, validate_schema):
    """Verify: Every sample audits cleanly."""
    files = sorted(p for p in samples_dir.glob("*") if p.suffix.lower() == ".fbx")
    manager, warn = fa.create_manager(fbx_module)
    try:
        for p in files:
            before = hashlib.sha256(p.read_bytes()).hexdigest()
            report = fa.audit_file(fbx_module, manager, p, fa.AuditOptions(), warn)
            assert report["audit"]["errors"] == [], f"{p.name}: {report['audit']['errors']}"
            assert report["usd_conversion_readiness"]["status"] in ("READY", "WARNING", "BLOCKED")
            assert report["statistics"]["node_count"] >= 0
            assert hashlib.sha256(p.read_bytes()).hexdigest() == before, f"{p.name} was modified"
            validate_schema(report)
    finally:
        manager.Destroy()
