import re
import sys

from waveleet.gui_runner import run_logged_process


def test_logged_process_captures_stdout_and_stderr_in_timestamped_log(tmp_path):
    command = [
        sys.executable,
        "-c",
        "import sys; print('standard output'); print('standard error', file=sys.stderr); sys.exit(7)",
    ]

    exit_code = run_logged_process(command, tmp_path)

    assert exit_code == 7
    log_files = list(tmp_path.glob("gui-*.log"))
    assert len(log_files) == 1
    assert re.fullmatch(r"gui-\d{8}-\d{6}-\d{6}\.log", log_files[0].name)
    log_contents = log_files[0].read_text(encoding="utf-8")
    assert "Started at " in log_contents
    assert "standard output" in log_contents
    assert "standard error" in log_contents


def test_logged_process_records_startup_errors(tmp_path):
    missing_command = str(tmp_path / "missing-gui-command")

    exit_code = run_logged_process([missing_command], tmp_path)

    assert exit_code == 1
    log_files = list(tmp_path.glob("gui-*.log"))
    assert len(log_files) == 1
    assert "Failed to start GUI:" in log_files[0].read_text(encoding="utf-8")
