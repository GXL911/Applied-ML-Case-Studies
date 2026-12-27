"""Preserve reviewed outputs while recording individual experiment attempts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def publish_once(path: Path, payload: str) -> bool:
    """Publish complete bytes without replacing a pre-existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return False
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        staged = Path(handle.name)
        handle.write(payload.encode("utf-8"))
    try:
        os.link(staged, path)
    except FileExistsError:
        return False
    finally:
        staged.unlink()
    return True


def write_experiment_report(
    run_dir: Path, reference: Path, result: dict, success_status: str,
) -> Path:
    payload = json.dumps(result, indent=2, allow_nan=False)
    report = run_dir / "run.json"
    if not publish_once(report, payload):
        raise FileExistsError(f"Experiment report already exists: {report}")
    if result["status"] == success_status:
        publish_once(reference, payload)
    return report
