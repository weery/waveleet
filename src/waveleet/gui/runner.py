"""Launch the GUI while storing each run's output in a timestamped log."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path


def run_logged_process(command: Sequence[str], log_directory: Path) -> int:
    log_directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")
    log_path = log_directory / f"gui-{timestamp}.log"

    with log_path.open("w", encoding="utf-8", buffering=1) as log_file:
        log_file.write(f"Started at {datetime.now().astimezone().isoformat()}\n")
        print(f"GUI output is being written to {log_path}")
        try:
            result = subprocess.run(
                command,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                check=False,
            )
        except OSError as error:
            log_file.write(f"Failed to start GUI: {error}\n")
            return 1
    return result.returncode


def main() -> None:
    command = [sys.executable, "-u", "-m", "waveleet.cli", "gui"]
    raise SystemExit(run_logged_process(command, Path("logs")))


if __name__ == "__main__":
    main()
