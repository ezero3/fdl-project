"""Offline owner-setup tests. No account, git checkout, network or browser required."""

import hashlib
import importlib.util
import subprocess
from pathlib import Path
from unittest.mock import Mock
from urllib.parse import parse_qs

import pytest

SPEC = importlib.util.spec_from_file_location(
    "owner_setup", Path(__file__).resolve().parents[1] / "apply_portfolio.py"
)
setup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(setup)
SHA = "a" * 40


class Service:
    def __init__(self):
        self.writes = []
        self.main = SHA
        self.login = setup.OWNER
        self.ci = "success"
        self.topic_set = sorted(setup.OLD_TOPICS)
        self.settings = dict(
            id=setup.REPO_ID,
            name=setup.OLD,
            default_branch="main",
            archived=False,
            private=False,
            permissions={"admin": True},
            description=setup.OLD_DESCRIPTION,
            homepage=None,
        )

    def __call__(self, path, method="GET", body=None, *, optional=False):
        if path == "user":
            return {"login": self.login}
        full = setup.OWNER + "/" + self.settings["name"]
        if method != "GET":
            self.writes.append((path, method, body))
            if path.endswith("/topics"):
                self.topic_set = body["names"]
            elif path.endswith("/git/refs/heads/main"):
                assert body == {"sha": SHA, "force": False}
                self.main = SHA
            else:
                assert method == "PATCH" and path == "repos/" + full
                self.settings.update(body)
            return {}
        if optional:
            if path != "repos/" + full:
                return None
            return dict(
                self.settings,
                full_name=full,
                topics=self.topic_set,
                html_url="https://github.com/" + full,
            )
        if "/git/ref/heads/" in path:
            return {"object": {"sha": self.main if path.endswith("/main") else SHA}}
        if "/compare/" in path:
            return {"status": "ahead", "ahead_by": 23, "behind_by": 0}
        assert "/actions/workflows/" + setup.WORKFLOW + "/runs?" in path
        query = parse_qs(path.split("?")[1])
        assert query["event"] == ["push"] and query["head_sha"] == [SHA]
        state = "completed" if self.ci else "queued"
        return {
            "workflow_runs": [
                dict(
                    head_sha=SHA,
                    event="push",
                    status=state,
                    conclusion=self.ci,
                    head_branch=query["branch"][0],
                    html_url="run",
                )
            ]
        }


@pytest.fixture
def service(monkeypatch):
    s = Service()
    monkeypatch.setattr(setup, "api", s)
    monkeypatch.setattr(setup, "checkout", lambda: SHA)
    monkeypatch.setattr(setup.webbrowser, "open", Mock())
    return s


def test_preview_matches_reviewed_image():
    image = (setup.ROOT / setup.PREVIEW).read_bytes()
    assert hashlib.sha256(image).hexdigest() == setup.DIGEST
    assert len(set(setup.TOPICS)) == 12


def test_read_only_default(service):
    setup.run()
    assert not service.writes
    setup.webbrowser.open.assert_not_called()


@pytest.mark.parametrize(
    "change",
    [
        {"id": 0},
        {"archived": True},
        {"private": True},
        {"default_branch": "dev"},
        {"permissions": {"admin": False}},
        {"description": "Changed"},
        {"homepage": "other"},
    ],
)
def test_unexpected_settings_stop_without_writes(service, change):
    service.settings.update(change)
    with pytest.raises(RuntimeError):
        setup.run(True)
    assert not service.writes


@pytest.mark.parametrize("issue", ["login", "topics", "branch", "failed", "pending"])
def test_conflicts(service, issue):
    if issue == "login":
        service.login = "another-account"
    elif issue == "topics":
        service.topic_set.append("unexpected")
    elif issue == "branch":
        service.main = "b" * 40
    else:
        service.ci = "failure" if issue == "failed" else None
    with pytest.raises(RuntimeError):
        setup.run(True)
    assert not service.writes


def test_owner_can_retry_after_partial_update(service):
    setup.run(True)
    assert [w[1] for w in service.writes] == ["PUT", "PATCH"]
    assert service.settings["name"] == setup.NEW
    assert service.settings["homepage"] == setup.SITE
    assert service.settings["description"] == setup.DESCRIPTION
    assert set(service.topic_set) == set(setup.TOPICS)
    setup.run(True)
    assert len(service.writes) == 2
    service.settings.update(name=setup.OLD, homepage=None)
    setup.run(True)
    assert len(service.writes) == 3 and service.writes[-1][1] == "PATCH"


def test_api_does_not_ignore_permission_errors(monkeypatch):
    denied = subprocess.CompletedProcess([], 1, stderr=b"HTTP 403")
    monkeypatch.setattr(subprocess, "run", Mock(return_value=denied))
    with pytest.raises(RuntimeError, match="403"):
        setup.current()


def test_reject_dirty_checkout(monkeypatch):
    monkeypatch.setattr(
        subprocess, "check_output", Mock(side_effect=[SHA, b"?? modified"])
    )
    with pytest.raises(RuntimeError, match="clean checkout"):
        setup.checkout()


def test_reviewed_fast_forward(service):
    service.main = setup.BASE
    setup.run()
    assert not service.writes
    for reviewed in (None, "f" * 40):
        with pytest.raises(RuntimeError):
            setup.run(True, reviewed)
        assert not service.writes
    setup.run(True, SHA)
    assert [w[1] for w in service.writes] == ["PATCH", "PUT", "PATCH"]
    assert service.writes[0][0].endswith("/git/refs/heads/main")
    assert service.main == SHA


def test_main_ci_failure_stops_settings(service, monkeypatch):
    service.main = setup.BASE

    def ci(path, branch, revision):
        if branch == "main":
            raise RuntimeError("Failed on main")
        return True

    monkeypatch.setattr(setup, "check_ci", ci)
    with pytest.raises(RuntimeError, match="Failed on main"):
        setup.run(True, SHA)
    assert service.main == SHA
    assert len(service.writes) == 1
    assert service.settings["name"] == setup.OLD


def test_no_fast_forward_on_red_branch(service):
    service.main = setup.BASE
    service.ci = "failure"
    with pytest.raises(RuntimeError, match="CI did not pass"):
        setup.run(True, SHA)
    assert not service.writes
