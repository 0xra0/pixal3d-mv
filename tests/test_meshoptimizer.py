"""CPU tests for the pinned meshoptimizer/gltfpack runner."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import meshoptimizer_runner as mo


def sample_glb(path):
    mesh = trimesh.creation.box(extents=(2.0, 1.0, 0.5))
    mesh.export(str(path))
    return path


@pytest.fixture
def mesh(tmp_path):
    return sample_glb(tmp_path / "in.glb")


class TestArguments:
    def test_defaults_are_optimize_only(self, mesh):
        a = mo.arguments(["asset", str(mesh)])
        assert a.name == "asset"
        assert a.compress is False
        assert a.simplify == 1.0
        assert a.keep_nodes is False
        assert a.precision == 16

    def test_flags_are_accepted(self, mesh):
        a = mo.arguments([
            "asset", str(mesh), "--compress", "--simplify", "0.5",
            "--keep-nodes", "--precision", "12", "--no-quantize",
        ])
        assert a.compress is True
        assert a.simplify == 0.5
        assert a.keep_nodes is True
        assert a.precision == 12
        assert a.no_quantize is True

    @pytest.mark.parametrize("bad", [
        ["--simplify", "0"], ["--simplify", "1.1"],
        ["--precision", "7"], ["--precision", "17"],
    ])
    def test_rejects_out_of_range_values(self, mesh, bad):
        with pytest.raises(SystemExit):
            mo.arguments(["asset", str(mesh), *bad])


class TestCommand:
    def test_command_pins_flags(self, mesh):
        a = mo.arguments(["asset", str(mesh), "--compress", "--simplify", "0.5"])
        cmd = mo.command(a, mesh, Path("/tmp/out.glb"))
        assert cmd[:4] == [str(mo.BINARY), "-i", str(mesh), "-o"]
        assert "-cc" in cmd
        assert "-si" in cmd and cmd[cmd.index("-si") + 1] == "0.5"

    def test_command_default_is_optimize_only(self, mesh):
        a = mo.arguments(["asset", str(mesh)])
        cmd = mo.command(a, mesh, Path("/tmp/out.glb"))
        assert "-cc" not in cmd and "-si" not in cmd
        assert "-noq" not in cmd

    def test_command_no_quantize(self, mesh):
        a = mo.arguments(["asset", str(mesh), "--no-quantize", "--keep-nodes"])
        cmd = mo.command(a, mesh, Path("/tmp/out.glb"))
        assert "-noq" in cmd and "-kn" in cmd


class TestInstall:
    def test_check_install_requires_setup(self, monkeypatch, tmp_path):
        monkeypatch.setattr(mo, "ROOT", tmp_path)
        with pytest.raises(RuntimeError, match="setup_meshoptimizer.sh"):
            mo.check_install()

    def test_check_install_returns_binary(self, monkeypatch, tmp_path):
        binary = tmp_path / "gltfpack"
        binary.write_text("#!/bin/sh\n")
        binary.chmod(0o755)
        monkeypatch.setattr(mo, "ROOT", tmp_path)
        assert mo.check_install() == binary


class TestOutput:
    def test_collect_rejects_missing_or_invalid_glb(self, tmp_path):
        with pytest.raises(RuntimeError, match="no GLB"):
            mo.collect(tmp_path)
        (tmp_path / "out.glb").write_bytes(b"not a glb")
        with pytest.raises(RuntimeError, match="invalid GLB"):
            mo.collect(tmp_path)

    def test_publish_writes_glb_and_report(self, tmp_path, mesh):
        a = mo.arguments(["asset", str(mesh), "--simplify", "0.5"])
        work = tmp_path / "work"
        work.mkdir()
        sample_glb(work / "out.glb")
        folder = mo.publish(a, work, mesh)
        assert (folder / "asset.glb").is_file()
        report = json.loads((folder / "run.json").read_text())
        assert report["name"] == "asset"
        assert report["simplify"] == 0.5
        assert report["tool"] == "meshoptimizer"

    def test_run_refuses_overwrite(self, tmp_path, mesh):
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(RuntimeError, match="overwrite"):
            mo.run(mo.arguments(["asset", str(mesh)]), out)


class TestCLI:
    def test_pa_help(self):
        here = Path(__file__).resolve().parents[1]
        env = dict(os.environ, COMFY_DIR=str(here))
        result = subprocess.run(
            [sys.executable, str(here / "pa.py"), "meshopt", "--help"],
            capture_output=True, text=True, cwd=here, env=env,
        )
        assert result.returncode == 0
        assert "--compress" in result.stdout


class TestEndToEnd:
    @pytest.mark.skipif(not (Path(__file__).resolve().parents[1] / "dev/meshoptimizer/gltfpack").is_file(),
                        reason="run ./setup_meshoptimizer.sh to build gltfpack")
    def test_real_glb_round_trip(self, tmp_path, mesh):
        out = tmp_path / "asset"
        result = mo.run(mo.arguments(["asset", str(mesh)]), out)
        glb = result / "asset.glb"
        assert glb.is_file()
        scene = trimesh.load(glb, force="scene", process=False)
        assert scene.geometry
        report = json.loads((result / "run.json").read_text())
        assert report["tool"] == "meshoptimizer"
