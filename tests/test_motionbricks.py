"""CPU tests for the motionbricks + PR#4 integration (no model inference needed)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import motionbricks_runner as mb


class TestArguments:
    def test_defaults(self):
        a = mb.arguments(["run1"])
        assert a.name == "run1"
        assert a.model == "soma"
        assert a.precision == "fp16"
        assert a.backend == "cpu"
        assert a.segments == 2
        assert a.clip is None

    def test_flags(self, tmp_path):
        clip = tmp_path / "clip.bvh"
        clip.write_text("HIERARCHY\n")
        a = mb.arguments(["run1", "--model", "unitree_g1", "--precision", "fp32",
                          "--backend", "auto", "--segments", "3", "--clip", str(clip)])
        assert a.model == "unitree_g1"
        assert a.precision == "fp32"
        assert a.backend == "auto"
        assert a.segments == 3
        assert a.clip == clip.resolve()

    def test_rejects_bad_model(self):
        with pytest.raises(SystemExit):
            mb.arguments(["run1", "--model", "bogus"])

    def test_rejects_bad_precision(self):
        with pytest.raises(SystemExit):
            mb.arguments(["run1", "--precision", "bf16"])

    def test_rejects_bad_backend(self):
        with pytest.raises(SystemExit):
            mb.arguments(["run1", "--backend", "trt"])

    def test_rejects_bad_segments(self):
        with pytest.raises(SystemExit):
            mb.arguments(["run1", "--segments", "0"])
        with pytest.raises(SystemExit):
            mb.arguments(["run1", "--segments", "9"])

    def test_rejects_missing_clip(self, tmp_path):
        with pytest.raises(SystemExit):
            mb.arguments(["run1", "--clip", str(tmp_path / "missing.bvh")])


class TestInstall:
    def test_check_install_requires_setup(self, monkeypatch, tmp_path):
        monkeypatch.setattr(mb, "ROOT", tmp_path / "empty")
        with pytest.raises(RuntimeError, match="setup_motionbricks.sh"):
            mb.check_install()

    def test_check_install_returns_python_and_src(self, monkeypatch, tmp_path):
        src = tmp_path / "src"
        (src / ".venv/bin").mkdir(parents=True)
        (src / "docs/examples").mkdir(parents=True)
        (src / ".venv/bin/python").write_text("#!/bin/sh\n")
        (src / "docs/examples/motionbricks_gen.py").write_text("# stub\n")
        monkeypatch.setattr(mb, "ROOT", tmp_path)
        python, source = mb.check_install()
        assert python == src / ".venv/bin/python"
        assert source == src


class TestCommand:
    def test_command_targets_example_with_flags(self, tmp_path):
        src = tmp_path / "src"
        python = src / ".venv/bin/python"
        a = mb.arguments(["run1", "--model", "unitree_g1", "--segments", "3"])
        cmd, env = mb.command(a, python, src)
        assert str(python) in cmd
        assert "motionbricks_gen.py" in " ".join(cmd)
        assert env["PA_MB_MODEL"] == "unitree_g1"
        assert env["PA_MB_SEGMENTS"] == "3"


class TestOutput:
    def test_bvh_header_contains_joints(self):
        names = ["root", "hips", "spine", "chest"]
        parents = [-1, 0, 1, 2]
        bvh = mb.build_bvh(names, parents, np.zeros((2, 4, 7)), sample_rate=30)
        assert bvh.startswith("HIERARCHY")
        assert "ROOT root" in bvh
        assert "JOINT chest" in bvh
        assert "MOTION" in bvh
        assert "Frames: 2" in bvh
        assert "Frame Time: 0.033333" in bvh

    def test_bvh_round_trip_channel_count(self):
        names = ["root", "hips"]
        parents = [-1, 0]
        poses = np.zeros((3, 2, 7))
        poses[:, :, :3] = np.array([0.1, 0.2, 0.3])
        bvh = mb.build_bvh(names, parents, poses, sample_rate=30)
        motion = bvh.split("MOTION")[1]
        frame_lines = [ln for ln in motion.splitlines() if ln.strip()]
        # Frames: line + Frame Time: line + 3 data lines
        data_lines = frame_lines[2:]
        assert len(data_lines) == 3
        # root: 3 pos + 3 rot, hips: 3 rot = 9 floats
        assert len(data_lines[0].split()) == 9

    def test_publish_writes_npz_bvh_and_report(self, tmp_path):
        a = mb.arguments(["run1"])
        motions = [np.zeros((4, 2, 7), dtype=np.float32)]
        names = ["root", "hips"]
        parents = [-1, 0]
        out = mb.publish(a, tmp_path / "out", motions, names, parents)
        assert (out / "run1.npz").is_file()
        assert (out / "run1.bvh").is_file()
        report = json.loads((out / "run.json").read_text())
        assert report["tool"] == "motionbricks"
        assert report["model"] == "soma"
        assert report["frames"] == [4]
        assert np.load(out / "run1.npz")["motion_0"].shape == (4, 2, 7)


    def test_publish_g1_dof_skips_bvh(self, tmp_path):
        a = mb.arguments(["g1", "--model", "unitree_g1"])
        motions = [np.zeros((5, 36), dtype=np.float32)]
        out = mb.publish(a, tmp_path / "out", motions, [], [], "dof")
        assert (out / "g1.npz").is_file()
        assert not (out / "g1.bvh").exists()
        report = json.loads((out / "run.json").read_text())
        assert report["layout"] == "dof" and report["bvh"] is False

    def test_collect_rejects_empty_npz(self, tmp_path):
        path = tmp_path / "empty.npz"
        np.savez(path)
        with pytest.raises(RuntimeError, match="no motion segments"):
            mb.collect(path)


class TestRun:
    def test_run_refuses_overwrite(self, tmp_path, monkeypatch):
        monkeypatch.setattr(mb, "ROOT", tmp_path / "empty")
        out = tmp_path / "run1"
        out.mkdir()
        (out / "sentinel").write_text("keep")
        with pytest.raises(RuntimeError, match="refusing to overwrite"):
            mb.run(mb.arguments(["run1"]), out)
        assert (out / "sentinel").read_text() == "keep"


class TestCLI:
    def test_pa_help(self):
        import subprocess
        proc = subprocess.run([sys.executable, str(HERE / "pa.py"), "motionbricks", "--help"],
                              capture_output=True, text=True, timeout=30)
        assert proc.returncode == 0, proc.stderr
        assert "motionbricks" in proc.stdout.lower()
        assert "--backend" in proc.stdout
