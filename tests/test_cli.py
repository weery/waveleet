import subprocess
from pathlib import Path

from PIL import Image
from typer.testing import CliRunner

from waveleet.cli import app


def test_generate_command_writes_png_frames_for_both_profiles(tmp_path):
    output_dir = tmp_path / "synthetic"
    result = CliRunner().invoke(
        app,
        [
            "generate",
            "--profile",
            "both",
            "--output-dir",
            str(output_dir),
            "--width",
            "32",
            "--height",
            "24",
            "--frames",
            "2",
        ],
    )

    assert result.exit_code == 0, result.output
    for profile in ("fast", "slow"):
        profile_dir = output_dir / profile
        images = sorted(profile_dir.glob("*.png"))
        assert len(images) == 2
        with Image.open(images[0]) as image:
            assert image.size == (32, 24)
            assert image.mode == "RGB"


def test_gui_command_help_is_available():
    result = CliRunner().invoke(app, ["gui", "--help"])

    assert result.exit_code == 0
    assert "Launch the Waveleet desktop application." in result.output


def test_generate_command_uses_duration_and_fps(tmp_path):
    output_dir = tmp_path / "synthetic"
    result = CliRunner().invoke(
        app,
        [
            "generate",
            "--profile",
            "fast",
            "--output-dir",
            str(output_dir),
            "--duration-seconds",
            "3",
            "--fps",
            "4",
        ],
    )

    assert result.exit_code == 0, result.output
    assert len(list((output_dir / "fast").glob("*.png"))) == 12


def test_generate_command_rejects_non_positive_duration(tmp_path):
    result = CliRunner().invoke(
        app,
        [
            "generate",
            "--duration-seconds",
            "0",
            "--output-dir",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 2


def test_generate_rejects_frames_and_duration_together(tmp_path):
    result = CliRunner().invoke(
        app,
        [
            "generate",
            "--frames",
            "10",
            "--duration-seconds",
            "3",
            "--output-dir",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 2
    assert "Use either --frames or --duration-seconds" in result.output


def test_encode_reference_generates_both_profiles(monkeypatch, tmp_path):
    calls = []

    def fake_run(command, check):
        calls.append(command)
        input_pattern = command[command.index("-i") + 1]
        assert len(list(Path(input_pattern).parent.glob("*.png"))) == 2
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("waveleet.cli.shutil.which", lambda _: "ffmpeg")
    monkeypatch.setattr("waveleet.cli.subprocess.run", fake_run)
    output = tmp_path / "reference.mp4"
    result = CliRunner().invoke(
        app,
        [
            "encode-reference",
            "--profile",
            "both",
            "--output",
            str(output),
            "--width",
            "32",
            "--height",
            "24",
            "--frames",
            "2",
        ],
    )

    assert result.exit_code == 0, result.output
    assert len(calls) == 2
    assert calls[0][-1] == str(tmp_path / "reference_fast.mp4")
    assert calls[1][-1] == str(tmp_path / "reference_slow.mp4")
    assert all("libx264" in command for command in calls)


def test_encode_reference_writes_separate_outputs_for_each_crf(monkeypatch, tmp_path):
    calls = []

    def fake_run(command, check):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("waveleet.cli.shutil.which", lambda _: "ffmpeg")
    monkeypatch.setattr("waveleet.cli.subprocess.run", fake_run)
    result = CliRunner().invoke(
        app,
        [
            "encode-reference",
            "--profile",
            "both",
            "--frames",
            "1",
            "--crf",
            "18",
            "--crf",
            "30",
            "--output",
            str(tmp_path / "reference.mp4"),
        ],
    )

    assert result.exit_code == 0, result.output
    assert len(calls) == 4
    assert [command[command.index("-crf") + 1] for command in calls] == [
        "18",
        "30",
        "18",
        "30",
    ]
    assert [Path(command[-1]).name for command in calls] == [
        "reference_fast_crf18.mp4",
        "reference_fast_crf30.mp4",
        "reference_slow_crf18.mp4",
        "reference_slow_crf30.mp4",
    ]


def test_encode_reference_uses_duration_and_fps(monkeypatch, tmp_path):
    calls = []

    def fake_run(command, check):
        calls.append(command)
        input_pattern = command[command.index("-i") + 1]
        assert len(list(Path(input_pattern).parent.glob("*.png"))) == 6
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("waveleet.cli.shutil.which", lambda _: "ffmpeg")
    monkeypatch.setattr("waveleet.cli.subprocess.run", fake_run)
    result = CliRunner().invoke(
        app,
        [
            "encode-reference",
            "--duration-seconds",
            "3",
            "--fps",
            "2",
            "--output",
            str(tmp_path / "duration.mp4"),
        ],
    )

    assert result.exit_code == 0, result.output
    assert calls[0][calls[0].index("-framerate") + 1] == "2"


def test_encode_reference_accepts_an_existing_png_sequence(monkeypatch, tmp_path):
    calls = []

    def fake_run(command, check):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("waveleet.cli.shutil.which", lambda _: "ffmpeg")
    monkeypatch.setattr("waveleet.cli.subprocess.run", fake_run)
    input_pattern = str(tmp_path / "frame_%04d.png")
    result = CliRunner().invoke(
        app,
        [
            "encode-reference",
            "--source",
            "png-sequence",
            "--input-pattern",
            input_pattern,
            "--output",
            str(tmp_path / "existing.mp4"),
            "--fps",
            "30",
        ],
    )

    assert result.exit_code == 0, result.output
    assert len(calls) == 1
    assert calls[0][calls[0].index("-i") + 1] == input_pattern
    assert calls[0][calls[0].index("-framerate") + 1] == "30"


def test_encode_reference_uses_explicit_ffmpeg_executable(monkeypatch, tmp_path):
    calls = []
    ffmpeg_path = tmp_path / "custom ffmpeg.exe"
    ffmpeg_path.touch()

    def fake_run(command, check):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("waveleet.cli.shutil.which", lambda _: None)
    monkeypatch.setattr("waveleet.cli.subprocess.run", fake_run)
    result = CliRunner().invoke(
        app,
        [
            "encode-reference",
            "--ffmpeg",
            str(ffmpeg_path),
            "--output",
            str(tmp_path / "reference.mp4"),
            "--frames",
            "1",
        ],
    )

    assert result.exit_code == 0, result.output
    assert calls[0][0] == str(ffmpeg_path.resolve())


def test_encode_reference_reports_missing_ffmpeg(monkeypatch, tmp_path):
    monkeypatch.setattr("waveleet.cli.shutil.which", lambda _: None)
    result = CliRunner().invoke(
        app,
        ["encode-reference", "--output", str(tmp_path / "reference.mp4")],
    )

    assert result.exit_code == 1
    assert "FFmpeg on PATH was not found" in result.output
