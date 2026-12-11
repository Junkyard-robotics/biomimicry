"""Setup: project folder, statuses, schemas, and an example whose media has not arrived."""

import json
from pathlib import Path

from typer.testing import CliRunner

from biomimicry.cli import app
from biomimicry.contracts import schema

ROOT = Path(__file__).resolve().parents[1]
cli = CliRunner()


def call(*args):
    result = cli.invoke(app, [*args, "--json"])
    return result.exit_code, json.loads(result.stdout)


def test_schemas_are_current():
    assert schema.stale(ROOT / "schemas") == []


def test_project_without_media_reports_missing_data(tmp_path):
    code, made = call("init", str(tmp_path / "p"), "--media", str(ROOT / "examples" / "dog"))
    assert made["status"] == "missing_data"
    code, ran = call("run", str(tmp_path / "p"))
    assert ran["status"] == "missing_data" and code != 0
    code, status = call("status", str(tmp_path / "p"))
    assert status["steps"]["s0"]["status"] == "missing_data"
    assert all(
        status["steps"][s]["status"] == "not_available" for s in ("s4", "s5", "s6", "s7", "s8")
    )


def test_set_validates_and_reports(tmp_path):
    call("init", str(tmp_path / "p"), "--media", str(ROOT / "examples" / "dog"))
    code, result = call("set", str(tmp_path / "p"), "seed", "3")
    assert code == 0 and result["set"] == {"seed": 3}
    code, result = call("set", str(tmp_path / "p"), "capture_mode", "Z")
    assert code != 0 and result["status"] == "failed_validation"
