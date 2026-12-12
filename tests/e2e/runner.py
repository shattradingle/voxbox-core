"""CLI entry point for the voxbox opaque-box E2E test suite."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_THIS_FILE = Path(__file__).resolve()
_E2E_DIR = _THIS_FILE.parent
_REPO_ROOT = _E2E_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.e2e import TIER_THRESHOLDS  # noqa: E402

_TIER_MARKERS: tuple[tuple[str, str], ...] = (
    ("1", "e2e_tier1"),
    ("2", "e2e_tier2"),
    ("3", "e2e_tier3"),
    ("4", "e2e_tier4"),
    ("self_test", "e2e_self_test"),
)


def resolve_python_executable(repo_root: Path = _REPO_ROOT) -> str:
    """Prefer <repo>/.venv/bin/python if it can import pytest, else sys.executable."""
    venv_py = repo_root / ".venv" / "bin" / "python"
    if venv_py.is_file():
        probe = subprocess.run(
            [str(venv_py), "-c", "import pytest"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if probe.returncode == 0:
            return str(venv_py)
    return sys.executable


def _build_child_env(live: bool) -> dict[str, str]:
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    repo_str = str(_REPO_ROOT)
    env["PYTHONPATH"] = f"{repo_str}{os.pathsep}{existing_pp}" if existing_pp else repo_str
    if live:
        env["VOXBOX_E2E_LIVE"] = "1"
    else:
        env.pop("VOXBOX_E2E_LIVE", None)
    return env


def _marker_for_args(tier: str, self_test: bool) -> str:
    if self_test:
        return "e2e_self_test"
    if tier == "all":
        return "e2e_tier1 or e2e_tier2 or e2e_tier3 or e2e_tier4"
    return f"e2e_tier{tier}"


def _count_collected_nodes(stdout: str) -> int:
    count = 0
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line or line.startswith(("=", "<", "-", "ERROR")):
            continue
        if "::" in line:
            count += 1
    return count


def collect_tier_counts(python_exe: str, env: dict[str, str]) -> tuple[dict[str, int], int]:
    """Collect test counts per tier and return (counts, error_exit_code_or_0)."""
    counts: dict[str, int] = {}
    for key, marker in _TIER_MARKERS:
        cmd = [
            python_exe,
            "-m",
            "pytest",
            str(_E2E_DIR),
            "--collect-only",
            "-q",
            "-W",
            "error::pytest.PytestUnknownMarkWarning",
            "-m",
            marker,
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode not in (0, 5):
            sys.stdout.write(proc.stdout)
            sys.stderr.write(proc.stderr)
            return counts, 2
        counts[key] = _count_collected_nodes(proc.stdout)
    return counts, 0


def check_thresholds(counts: dict[str, int], tier: str) -> list[str]:
    """Validate collected tier counts against TIER_THRESHOLDS."""
    tiers_to_check = ("1", "2", "3", "4") if tier == "all" else (tier,)
    failures: list[str] = []
    for key in tiers_to_check:
        minimum = TIER_THRESHOLDS[key]
        actual = counts.get(key, 0)
        if actual < minimum:
            failures.append(f"Tier {key}: collected {actual} < threshold {minimum}")
    return failures


def _parse_junit_xml(xml_path: Path) -> dict[str, Any]:
    if not xml_path.is_file():
        return {"total": 0, "passed": 0, "failed": 0, "errors": 0, "skipped": 0, "duration_s": 0.0}
    tree = ET.parse(xml_path)
    root = tree.getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    total = sum(int(s.attrib.get("tests", 0)) for s in suites)
    failed = sum(int(s.attrib.get("failures", 0)) for s in suites)
    errors = sum(int(s.attrib.get("errors", 0)) for s in suites)
    skipped = sum(int(s.attrib.get("skipped", 0)) for s in suites)
    duration_s = round(sum(float(s.attrib.get("time", 0.0)) for s in suites), 4)
    passed = max(0, total - failed - errors - skipped)
    return {
        "total": total,
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
        "duration_s": duration_s,
    }


def _write_report(path_str: str | None, payload: dict[str, Any]) -> None:
    if not path_str:
        return
    out = Path(path_str)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run voxbox opaque-box E2E tests.")
    parser.add_argument("--tier", choices=("1", "2", "3", "4", "all"), default="all")
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--check-thresholds", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--report-json", type=str, default=None)
    return parser


def _emit_report(
    args: argparse.Namespace,
    mode: str,
    tier_label: str,
    counts: dict[str, int],
    threshold_failures: list[str],
    results: dict[str, Any],
    exit_code: int,
) -> dict[str, Any]:
    report = {
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": mode,
        "tier": tier_label,
        "live": bool(args.live),
        "check_thresholds": bool(args.check_thresholds),
        "thresholds": dict(TIER_THRESHOLDS),
        "collected_counts": counts,
        "threshold_passed": len(threshold_failures) == 0,
        "threshold_failures": threshold_failures,
        "results": results,
        "exit_code": exit_code,
    }
    _write_report(args.report_json, report)
    return report


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    python_exe = resolve_python_executable()
    env = _build_child_env(live=args.live)

    counts, coll_err = collect_tier_counts(python_exe, env)
    if coll_err != 0:
        return coll_err

    threshold_failures = check_thresholds(counts, args.tier) if args.check_thresholds else []
    threshold_passed = len(threshold_failures) == 0
    mode = "self-test" if args.self_test else ("collect-only" if args.collect_only else "run")
    tier_label = "self-test" if args.self_test else args.tier

    if args.collect_only:
        exit_code = 0 if threshold_passed else 1
        empty_res = {"total": 0, "passed": 0, "failed": 0, "errors": 0, "skipped": 0, "duration_s": 0.0}
        report = _emit_report(args, mode, tier_label, counts, threshold_failures, empty_res, exit_code)
        print(json.dumps(report, indent=2))
        return exit_code

    marker = _marker_for_args(args.tier, args.self_test)
    with tempfile.TemporaryDirectory() as tmpdir:
        junit_path = Path(tmpdir) / "junit.xml"
        cmd = [
            python_exe,
            "-m",
            "pytest",
            str(_E2E_DIR),
            "-W",
            "error::pytest.PytestUnknownMarkWarning",
            "-m",
            marker,
            f"--junitxml={junit_path}",
        ]
        proc = subprocess.run(cmd, cwd=str(_REPO_ROOT), env=env, timeout=600, check=False)
        results = _parse_junit_xml(junit_path)

    if proc.returncode in (2, 3, 4, 5):
        exit_code = 2
    elif proc.returncode != 0 or not threshold_passed or results["skipped"] > 0:
        exit_code = 1
    else:
        exit_code = 0

    _emit_report(args, mode, tier_label, counts, threshold_failures, results, exit_code)
    if not threshold_passed:
        for msg in threshold_failures:
            sys.stderr.write(f"THRESHOLD FAILURE: {msg}\n")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
