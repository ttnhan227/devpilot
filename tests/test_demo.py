"""Day 7 smoke test verifying scripts/demo.py runs cleanly in offline mode."""

from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_offline_demo_script_exits_zero() -> None:
    """scripts/demo.py --mode offline must exercise all 6 steps and exit with code 0."""
    result = subprocess.run(
        [sys.executable, "scripts/demo.py", "--mode", "offline"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, f"stderr:\n{result.stderr}\nstdout:\n{result.stdout}"
    for marker in (
        "[1/6]",
        "[2/6]",
        "[3/6]",
        "[4/6]",
        "[5/6]",
        "[6/6]",
        "X-Trace-Id",
        "ToolSecurityError",
        "100.0%",
    ):
        assert marker in result.stdout
