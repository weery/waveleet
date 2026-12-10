"""Command-line tools for Waveleet."""

import shutil
import subprocess
import tempfile
from enum import Enum
from pathlib import Path

import typer
from PIL import Image

from waveleet.core.synthetic import (
    RGBSequence,
    fast_motion_sequence,
    slow_detailed_sequence,
)

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    """Waveleet codec tools."""


@app.command()
def gui() -> None:
    """Launch the Waveleet desktop application."""
    try:
        from waveleet.gui import run_gui
    except ModuleNotFoundError as error:
        if error.name != "PyQt6":
            raise
        typer.echo(
            "The desktop application requires PyQt6. Install it with "
            "'uv sync --extra gui'.",
            err=True,
        )
        raise typer.Exit(code=1) from error

    raise typer.Exit(code=run_gui())


class Profile(str, Enum):
    FAST = "fast"
    SLOW = "slow"
    BOTH = "both"


class VideoSource(str, Enum):
    SYNTHETIC = "synthetic"
    PNG_SEQUENCE = "png-sequence"


@app.command()
def generate(
    profile: Profile = typer.Option(
        Profile.BOTH,
        help="Which synthetic motion profile to generate.",
    ),
    output_dir: Path = typer.Option(
        Path("data/generated"),
        "--output-dir",
        "-o",
        help="Directory to write profile folders and PNG frames into.",
    ),
    width: int = typer.Option(160, min=1, help="Frame width in pixels."),
    height: int = typer.Option(96, min=1, help="Frame height in pixels."),
    frames: int | None = typer.Option(
        None,
        min=1,
        help="Number of frames per profile; mutually exclusive with --duration-seconds.",
    ),
    duration_seconds: int | None = typer.Option(
        None,
        min=1,
        help="Sequence duration; frame count is duration multiplied by --fps.",
    ),
    fps: int = typer.Option(24, min=1, help="Frame rate used with --duration-seconds."),
    seed: int = typer.Option(0, help="Seed used for repeatable scene details."),
) -> None:
    """Generate synthetic image sequences as PNG files."""
    frame_count = _resolve_frame_count(frames, duration_seconds, fps)
    generators = {
        Profile.FAST: fast_motion_sequence,
        Profile.SLOW: slow_detailed_sequence,
    }
    profiles = tuple(generators) if profile is Profile.BOTH else (profile,)

    for selected_profile in profiles:
        sequence = generators[selected_profile](
            width=width,
            height=height,
            frame_count=frame_count,
            seed=seed,
        )
        profile_dir = output_dir / selected_profile.value
        _save_sequence(sequence, profile_dir)

        typer.echo(
            f"Wrote {frame_count} {selected_profile.value} frames to {profile_dir}"
        )


@app.command()
def encode_reference(
    ffmpeg_executable: str | None = typer.Option(
        None,
        "--ffmpeg",
        help="FFmpeg executable path or command name; defaults to searching PATH.",
    ),
    output: Path = typer.Option(
        Path("data/generated/reference.mp4"),
        "--output",
        "-o",
        help="Output H.264 MP4 file (or base name when generating both profiles).",
    ),
    source: VideoSource = typer.Option(
        VideoSource.SYNTHETIC,
        help="Generate a synthetic profile or encode an existing PNG sequence.",
    ),
    profile: Profile = typer.Option(
        Profile.FAST,
        help="Synthetic profile to encode; 'both' writes separate MP4 files.",
    ),
    input_pattern: str | None = typer.Option(
        None,
        "--input-pattern",
        help="FFmpeg image sequence pattern, e.g. frames/frame_%04d.png.",
    ),
    fps: int = typer.Option(24, min=1, help="Video frame rate."),
    width: int = typer.Option(160, min=1, help="Synthetic frame width in pixels."),
    height: int = typer.Option(96, min=1, help="Synthetic frame height in pixels."),
    frames: int | None = typer.Option(
        None,
        min=1,
        help="Synthetic frame count; mutually exclusive with --duration-seconds.",
    ),
    duration_seconds: int | None = typer.Option(
        None,
        min=1,
        help="Synthetic video duration; frame count is duration multiplied by --fps.",
    ),
    seed: int = typer.Option(0, help="Seed used for repeatable scene details."),
    crf: list[int] = typer.Option(
        [18],
        min=0,
        max=51,
        help="H.264 quality setting (0-51); repeat to create multiple encodes.",
    ),
) -> None:
    """Encode synthetic or PNG image sequences as reference H.264 MP4 video."""
    if output.suffix.lower() != ".mp4":
        raise typer.BadParameter("Output filename must end in .mp4.")
    if source is VideoSource.PNG_SEQUENCE and input_pattern is None:
        raise typer.BadParameter("--input-pattern is required for png-sequence input.")
    if source is VideoSource.SYNTHETIC and input_pattern is not None:
        raise typer.BadParameter(
            "--input-pattern is only valid for png-sequence input."
        )
    if source is VideoSource.PNG_SEQUENCE and (
        frames is not None or duration_seconds is not None
    ):
        raise typer.BadParameter(
            "--frames and --duration-seconds apply only to synthetic input."
        )
    frame_count = _resolve_frame_count(frames, duration_seconds, fps)

    ffmpeg = _resolve_ffmpeg(ffmpeg_executable)
    if ffmpeg is None:
        requested = f" '{ffmpeg_executable}'" if ffmpeg_executable else " on PATH"
        typer.echo(f"FFmpeg{requested} was not found.", err=True)
        raise typer.Exit(code=1)

    output.parent.mkdir(parents=True, exist_ok=True)

    if source is VideoSource.PNG_SEQUENCE:
        png_input_pattern = input_pattern
        if png_input_pattern is None:
            raise typer.BadParameter(
                "--input-pattern is required for png-sequence input."
            )
        for quality in crf:
            video_output = _crf_output_path(output, quality, len(crf) > 1)
            _run_ffmpeg(
                ffmpeg=ffmpeg,
                input_pattern=png_input_pattern,
                output=video_output,
                fps=fps,
                crf=quality,
            )
            typer.echo(f"Wrote CRF {quality} reference video to {video_output}")
        return

    generators = {
        Profile.FAST: fast_motion_sequence,
        Profile.SLOW: slow_detailed_sequence,
    }
    profiles = tuple(generators) if profile is Profile.BOTH else (profile,)

    for selected_profile in profiles:
        sequence = generators[selected_profile](
            width=width,
            height=height,
            frame_count=frame_count,
            seed=seed,
        )
        profile_output = (
            output.with_name(f"{output.stem}_{selected_profile.value}{output.suffix}")
            if profile is Profile.BOTH
            else output
        )
        profile_output.parent.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix="waveleet-") as temporary_dir:
            frame_dir = Path(temporary_dir)
            _save_sequence(sequence, frame_dir)
            for quality in crf:
                video_output = _crf_output_path(
                    profile_output,
                    quality,
                    len(crf) > 1,
                )
                _run_ffmpeg(
                    ffmpeg=ffmpeg,
                    input_pattern=str(frame_dir / "frame_%04d.png"),
                    output=video_output,
                    fps=fps,
                    crf=quality,
                )
                typer.echo(
                    f"Wrote {selected_profile.value} CRF {quality} reference "
                    f"video to {video_output}"
                )


def _save_sequence(frames: RGBSequence, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for frame_index, frame in enumerate(frames):
        Image.fromarray(frame).save(output_dir / f"frame_{frame_index:04d}.png")


def _resolve_ffmpeg(executable: str | None) -> str | None:
    if executable is None:
        return shutil.which("ffmpeg")

    resolved = shutil.which(executable)
    if resolved is not None:
        return resolved

    executable_path = Path(executable).expanduser()
    if executable_path.is_file():
        return str(executable_path.resolve())

    return None


def _resolve_frame_count(
    frames: int | None,
    duration_seconds: int | None,
    fps: int,
) -> int:
    if frames is not None and duration_seconds is not None:
        raise typer.BadParameter("Use either --frames or --duration-seconds, not both.")
    if duration_seconds is not None:
        return duration_seconds * fps
    return frames if frames is not None else 24


def _crf_output_path(output: Path, crf: int, multiple_crfs: bool) -> Path:
    if not multiple_crfs:
        return output
    return output.with_name(f"{output.stem}_crf{crf}{output.suffix}")


def _run_ffmpeg(
    ffmpeg: str,
    input_pattern: str,
    output: Path,
    fps: int,
    crf: int,
) -> None:
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-framerate",
        str(fps),
        "-i",
        input_pattern,
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        raise typer.Exit(code=result.returncode)


if __name__ == "__main__":
    app()
