"""Quality gate classification uses actual pytest JUnit conventions."""
from xml.etree import ElementTree as ET

from scripts import check_uvi


def report(tmp_path, *, extra=(), missing=(), duplicate=(), passing=True):
    suite = ET.Element("testsuite")
    if passing:
        ET.SubElement(suite, "testcase", classname="tests.synthetic", name="test_passed")
    for key, reason in [
        *((item, "pytest.xfail") for item in sorted(check_uvi.KNOWN_XFAILS - set(missing))),
        *((item, "pytest.xfail") for item in duplicate),
        *extra,
    ]:
        module, name = key.split("::", 1)
        case = ET.SubElement(suite, "testcase", classname=module, name=name)
        ET.SubElement(case, "skipped", type=reason)
    result = tmp_path / "report.xml"
    ET.ElementTree(suite).write(result, encoding="utf-8")
    return result


def test_known_debt_only(tmp_path):
    assert check_uvi.audit(report(tmp_path)) == []


def test_unlisted_skip_and_unlisted_expected_failure_are_red(tmp_path):
    issues = check_uvi.audit(report(tmp_path, extra=[
        ("tests.extra::test_ignored", "pytest.skip"),
        ("tests.extra::test_masked", "pytest.xfail"),
    ]))
    assert len(issues) == 2
    assert "test_ignored" in issues[0]
    assert "test_masked" in issues[1]


def test_stale_and_duplicate_entries_are_red(tmp_path, monkeypatch):
    first, second = "tests.synthetic::test_missing", "tests.synthetic::test_repeated"
    monkeypatch.setattr(check_uvi, "KNOWN_XFAILS", frozenset({first, second}))
    issues = check_uvi.audit(report(tmp_path, missing=[first], duplicate=[second]))
    assert len(issues) == 2
    assert first in issues[0]
    assert second in issues[1]


def test_empty_report_is_not_green(tmp_path):
    empty = report(tmp_path, missing=check_uvi.KNOWN_XFAILS, passing=False)
    assert check_uvi.audit(empty) == ["Le rapport ne contient aucun test."]
