"""Read the WFDB specification's test records with this checkout of wfdb.

The test records and the WFDB Python adapter live in the specification
repository. Set ``WFDB_SPEC_DIR`` to a checkout of it at the commit pinned in
``spec_conformance.json``; without it, these tests are skipped. Every case must
give the expected values, except the known gaps listed in that file, each with
its expected status and the issue that tracks it. A known gap that starts
passing also fails, so that its entry is removed and its issue closed.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

CONFIG_PATH = Path(__file__).with_name("spec_conformance.json")
CONFIG = json.loads(CONFIG_PATH.read_text())
SPEC_DIR = os.environ.get("WFDB_SPEC_DIR")


def _spec_cases():
    """Return the names of the test cases in the specification checkout."""
    if not SPEC_DIR:
        return []
    records = Path(SPEC_DIR) / "tests" / "records"
    return sorted(path.name for path in records.iterdir() if path.is_dir())


CASES = _spec_cases()

pytestmark = pytest.mark.skipif(
    not SPEC_DIR, reason="WFDB_SPEC_DIR is not set to a wfdb-spec checkout"
)


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """Run the specification's report on every case, using this wfdb."""
    spec = Path(SPEC_DIR)
    commit = subprocess.run(
        ["git", "-C", str(spec), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    if commit and commit != CONFIG["spec_commit"]:
        pytest.fail(
            f"WFDB_SPEC_DIR is at {commit}, but spec_conformance.json pins "
            f"{CONFIG['spec_commit']}"
        )
    output = tmp_path_factory.mktemp("spec") / "results.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(spec / "tests" / "report.py"),
            "run",
            "--name",
            "WFDB Python",
            "--version",
            "checkout",
            "--output",
            str(output),
            "--",
            sys.executable,
            str(spec / "tests" / "adapters" / "wfdb-python" / "adapter.py"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        pytest.fail(f"report.py failed:\n{proc.stdout}\n{proc.stderr}")
    report = json.loads(output.read_text())
    return {result["case"]: result for result in report["results"]}


@pytest.mark.parametrize("case", CASES)
def test_spec_case(results, case):
    """A case passes unless it is a known gap with the recorded status."""
    result = results[case]
    gap = CONFIG["known_gaps"].get(case)
    details = "\n".join(result["messages"])
    if gap is None:
        assert result["status"] == "pass", (
            f"{case} now gives status {result['status']!r}; fix the regression, "
            f"or list it as a known gap with an issue.\n{details}"
        )
    elif result["status"] == "pass":
        pytest.fail(
            f"{case} now passes; remove it from the known gaps in "
            f"{CONFIG_PATH.name} and close #{gap['issue']}."
        )
    else:
        assert result["status"] == gap["status"], (
            f"{case} (#{gap['issue']}) now gives status {result['status']!r} "
            f"instead of {gap['status']!r}.\n{details}"
        )


def test_known_gaps_are_spec_cases():
    """Every listed gap names a case in the pinned specification."""
    unknown = sorted(set(CONFIG["known_gaps"]) - set(CASES))
    assert not unknown, f"Known gaps not in the specification: {unknown}"
