"""CPU tests for the pinned Khronos glTF-Validator integration."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import trimesh

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import gltfvalidator_runner as gv


@pytest.fixture
def mesh(tmp_path):
    path = tmp_path / "in.glb"
    trimesh.creation.box(extents=(1.0, 2.0, 3.0)).export(str(path))
    return path


def fake_root(tmp_path, report=None, exit_code=0):
    """Build a fake install root with a node shim emitting a JSON report."""
    root = tmp_path / "root"
    root.mkdir()
    report = report if report is not None else {
        "uri": "in.glb", "validatorVersion": "2.0.0-dev.3.10",
        "issues": {"numErrors": 0, "numWarnings": 0, "numInfos": 0, "numHints": 0,
                   "messages": [], "truncated": False},
    }
    shim = root / "validate.js"
    shim.write_text("// fake\n")
    bin_dir = root / "node/bin"
    bin_dir.mkdir(parents=True)
    node = bin_dir / "node"
    node.write_text(
        "#!/bin/sh\n"
        "cat > /dev/null\n"  # swallow the JSON option payload from stdin
        f"cat <<'JSON'\n{json.dumps(report)}\nJSON\n"
        f"exit {exit_code}\n"
    )
    node.chmod(0o755)
    return root


class TestArguments:
    def test_defaults(self, mesh):
        a = gv.arguments(["asset", str(mesh)])
        assert a.name == "asset"
        assert a.asset == mesh.resolve()
        assert a.max_issues == 0
        assert a.ignore == []
        assert a.fail_on == "none"

    def test_flags(self, mesh):
        a = gv.arguments(["asset", str(mesh), "--max-issues", "10",
                          "--ignore", "A", "--ignore", "B", "--fail-on", "warning"])
        assert a.max_issues == 10
        assert a.ignore == ["A", "B"]
        assert a.fail_on == "warning"

    def test_rejects_bad_fail_on(self, mesh):
        with pytest.raises(SystemExit):
            gv.arguments(["asset", str(mesh), "--fail-on", "bogus"])

    def test_rejects_negative_max_issues(self, mesh):
        with pytest.raises(SystemExit):
            gv.arguments(["asset", str(mesh), "--max-issues", "-1"])

    def test_rejects_missing_asset(self, tmp_path):
        with pytest.raises(SystemExit):
            gv.arguments(["asset", str(tmp_path / "missing.glb")])


class TestCommand:
    def test_command_invokes_node_with_helper_and_payload(self, mesh, tmp_path):
        root = fake_root(tmp_path)
        a = gv.arguments(["asset", str(mesh), "--max-issues", "5", "--ignore", "X"])
        cmd, payload = gv.command(a, mesh, root)
        assert str(root / "node/bin/node") == cmd[0]
        assert str(root / "validate.js") == cmd[1]
        opts = json.loads(payload)
        assert opts["uri"] == mesh.name
        assert opts["asset"] == str(mesh)
        assert opts["maxIssues"] == 5
        assert opts["ignoredIssues"] == ["X"]


class TestInstall:
    def test_check_install_requires_node_and_helper(self, tmp_path, monkeypatch):
        monkeypatch.setattr(gv, "ROOT", tmp_path / "empty")
        with pytest.raises(RuntimeError, match="setup_gltfvalidator.sh"):
            gv.check_install()

    def test_check_install_returns_root_when_ready(self, tmp_path, monkeypatch):
        root = fake_root(tmp_path)
        monkeypatch.setattr(gv, "ROOT", root)
        assert gv.check_install() == root


class TestValidation:
    def test_validate_runs_node_and_returns_report(self, mesh, tmp_path, monkeypatch):
        root = fake_root(tmp_path)
        monkeypatch.setattr(gv, "ROOT", root)
        a = gv.arguments(["asset", str(mesh)])
        report = gv.validate(a, mesh, root)
        assert report["validatorVersion"] == "2.0.0-dev.3.10"

    def test_should_fail_honors_fail_on_threshold(self, mesh):
        counts = {"numErrors": 0, "numWarnings": 1, "numInfos": 2, "numHints": 3}
        assert gv.should_fail(counts, "none") is False
        assert gv.should_fail(counts, "error") is False
        assert gv.should_fail(counts, "warning") is True
        assert gv.should_fail(counts, "info") is True
        assert gv.should_fail(counts, "hint") is True


class TestOutput:
    def test_publish_writes_report_and_run_json(self, mesh, tmp_path, monkeypatch):
        root = fake_root(tmp_path)
        monkeypatch.setattr(gv, "ROOT", root)
        a = gv.arguments(["asset", str(mesh), "--fail-on", "warning"])
        report = {"uri": "in.glb", "validatorVersion": "2.0.0-dev.3.10",
                  "issues": {"numErrors": 0, "numWarnings": 1, "numInfos": 0,
                             "numHints": 0, "messages": [], "truncated": False}}
        out = tmp_path / "out"
        result = gv.publish(a, out, report)
        assert (result / "asset.report.json").is_file()
        assert json.loads((result / "asset.report.json").read_text()) == report
        meta = json.loads((result / "run.json").read_text())
        assert meta["tool"] == "gltf-validator"
        assert meta["fail_on"] == "warning"
        assert meta["numErrors"] == 0 and meta["numWarnings"] == 1


class TestRun:
    def test_run_refuses_overwrite(self, mesh, tmp_path, monkeypatch):
        root = fake_root(tmp_path)
        monkeypatch.setattr(gv, "ROOT", root)
        out = tmp_path / "asset"
        out.mkdir()
        (out / "sentinel").write_text("keep")
        a = gv.arguments(["asset", str(mesh)])
        with pytest.raises(RuntimeError, match="refusing to overwrite"):
            gv.run(a, out)
        assert (out / "sentinel").read_text() == "keep"

    def test_run_publishes_report(self, mesh, tmp_path, monkeypatch):
        root = fake_root(tmp_path)
        monkeypatch.setattr(gv, "ROOT", root)
        a = gv.arguments(["asset", str(mesh)])
        result = gv.run(a, tmp_path / "asset")
        assert (result / "asset.report.json").is_file()
        assert (result / "run.json").is_file()


class TestCLI:
    def test_pa_help(self):
        proc = subprocess.run([sys.executable, str(HERE / "pa.py"), "gltfval", "--help"],
                              capture_output=True, text=True, timeout=30)
        assert proc.returncode == 0, proc.stderr
        assert "glTF-Validator" in proc.stdout or "gltf-validator" in proc.stdout.lower()
        assert "--fail-on" in proc.stdout


class TestEndToEnd:
    @pytest.mark.skipif(
        not (HERE / "dev/gltfvalidator/validate.js").is_file()
        or not (HERE / "dev/gltfvalidator/node/bin/node").exists(),
        reason="run ./setup_gltfvalidator.sh for the real validator")
    def test_real_glb_validation(self, mesh, tmp_path):
        a = gv.arguments(["asset", str(mesh)])
        result = gv.run(a, tmp_path / "asset")
        report = json.loads((result / "asset.report.json").read_text())
        assert report["validatorVersion"]
        assert report["issues"]["numErrors"] == 0
