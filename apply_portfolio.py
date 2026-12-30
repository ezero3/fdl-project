"""Owner setup for WaferScope. See PORTFOLIO_SETUP.md before applying."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from urllib.parse import urlencode

OWNER = "ezero3"
REPO_ID = 1348417339
OLD = "fdl-project"
NEW = "wafer-classification"
SITE = "https://simone-ragusini.trail-seahorse.workers.dev/en/projects/wafer-classification"
DESCRIPTION = (
    "Deep learning for semiconductor wafer maps. Compare two models in your browser "
    "and explore results across nine classes on the WM-811K dataset."
)
TOPICS = (
    "deep-learning computer-vision semiconductor wafer-map wm-811k image-classification "
    "pytorch resnet convnext vision-transformer gradcam onnx"
).split()
PREVIEW = "docs/assets/social-preview.png"
DIGEST = "78b47813a6ba88478526b63aa80543d11f2e56cfd40c2d13e558a28212f223f1"
WORKFLOW = "ci.yml"
ROOT = Path(__file__).resolve().parent
BRANCH = "feature/portfolio-ready"
BASE = "1efbdb2e3043d29bf5425eec4afcf300cfd0e751"
OLD_DESCRIPTION = (
    "Deep learning project for semiconductor wafer map failure-pattern classification "
    "using the MIR WM-811K dataset."
)
OLD_TOPICS = {"deep-learning", "experiments", "fine-tuning", "gradcam", "wafer-map"}


def api(path, method="GET", body=None, *, optional=False):
    """Use only the active github.com session. Never read or print credentials."""
    args = ["gh", "api", "--hostname", "github.com", "--method", method, path]
    if body is not None:
        args += ["--input", "-"]
    result = subprocess.run(
        args,
        input=json.dumps(body).encode() if body is not None else None,
        capture_output=True,
        timeout=45,
    )
    if result.returncode:
        error = result.stderr.decode(errors="replace").strip()
        if optional and method == "GET" and "HTTP 404" in error:
            return None
        raise RuntimeError(error or "GitHub CLI failed")
    return json.loads(result.stdout)


def current():
    for name in (NEW, OLD):
        repo = api(f"repos/{OWNER}/{name}", optional=True)
        if repo is None:
            continue
        if (
            repo["id"] != REPO_ID
            or repo["full_name"] != f"{OWNER}/{name}"
            or repo["default_branch"] != "main"
            or repo["archived"]
            or repo["private"]
        ):
            raise RuntimeError(
                "Unexpected repository or name conflict. Review the project."
            )
        return repo
    raise RuntimeError("Project unavailable. Check your GitHub CLI login.")


def plan(repo):
    if (repo["description"] or "").strip() not in ("", OLD_DESCRIPTION, DESCRIPTION):
        raise RuntimeError("Description changed. Check the current wording.")
    if repo["homepage"] not in (None, "", SITE):
        raise RuntimeError("Website changed. Check the current URL.")
    if set(repo["topics"]) not in (OLD_TOPICS, set(TOPICS)):
        raise RuntimeError("Topics changed. Review them before replacing anything.")
    desired = {"name": NEW, "description": DESCRIPTION, "homepage": SITE}
    return {k: v for k, v in desired.items() if repo[k] != v}


def head(path, branch):
    return api(f"{path}/git/ref/heads/{branch}")["object"]["sha"]


def check_ci(path, branch, sha):
    query = urlencode(
        {"event": "push", "branch": branch, "head_sha": sha, "per_page": 1}
    )
    runs = api(f"{path}/actions/workflows/{WORKFLOW}/runs?{query}")["workflow_runs"]
    if not runs:
        return False
    run = runs[0]
    if run["head_sha"] != sha or run["head_branch"] != branch or run["event"] != "push":
        raise RuntimeError("Unexpected workflow revision.")
    print("CI:", run["html_url"], run["status"], run["conclusion"])
    if run["status"] != "completed":
        return False
    if run["conclusion"] != "success":
        raise RuntimeError("CI did not pass. Inspect the run before continuing.")
    return True


def checkout():
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, timeout=10
    ).strip()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, timeout=10):
        raise RuntimeError("Use a clean checkout. Preserve any local work.")
    preview = ROOT / PREVIEW
    if hashlib.sha256(preview.read_bytes()).hexdigest() != DIGEST:
        raise RuntimeError("Unexpected preview. Review the image before continuing.")
    return commit


def ready(path, sha, apply, reviewed):
    main = head(path, "main")
    if main != sha:
        if main != BASE or head(path, BRANCH) != sha:
            raise RuntimeError("Branch drift. Review both tips before continuing.")
        compare = api(f"{path}/compare/{main}...{sha}")
        if compare["status"] != "ahead" or compare["behind_by"] != 0:
            raise RuntimeError("Fast-forward is not possible.")
        print(f"Fast-forward main from {main} to {sha} ({compare['ahead_by']} commits)")
        if not check_ci(path, BRANCH, sha):
            raise RuntimeError("Wait for the exact branch commit to pass CI.")
        if not apply:
            return
        if reviewed != sha:
            raise RuntimeError("The owner must explicitly approve this exact commit.")
        if head(path, "main") != main or head(path, BRANCH) != sha:
            raise RuntimeError("Branch changed during review.")
        api(f"{path}/git/refs/heads/main", "PATCH", {"sha": sha, "force": False})
        print("Fast-forward requested. Waiting for the new main workflow.")
        for _ in range(60):
            if head(path, "main") != sha:
                raise RuntimeError("Unexpected main after update.")
            if check_ci(path, "main", sha):
                return
            time.sleep(20)
        raise RuntimeError(
            "Main CI still pending. Re-run after the workflow completes."
        )
    if not check_ci(path, "main", sha):
        raise RuntimeError("Wait for main CI, then rerun the same command.")


def run(apply=False, reviewed=None):
    user = api("user")["login"]
    repo = current()
    path = "repos/" + repo["full_name"]
    if apply and (user != OWNER or not repo["permissions"].get("admin")):
        raise RuntimeError(
            "Apply requires the owner's authenticated GitHub CLI account."
        )
    sha = checkout()
    changes = plan(repo)
    print("Account:", user, "Project:", path, "Revision:", sha)
    print("Proposed settings:", json.dumps(changes, indent=2))
    print("Current topics:", ", ".join(sorted(repo["topics"])))
    print("Target topics:", ", ".join(TOPICS))
    ready(path, sha, apply, reviewed)
    if not apply:
        print("Dry run complete. No changes.")
        return

    latest = current()
    if latest["full_name"] != repo["full_name"] or head(path, "main") != sha:
        raise RuntimeError("Repository changed during setup.")
    changes = plan(latest)
    if set(latest["topics"]) != set(TOPICS):
        api(f"{path}/topics", "PUT", {"names": TOPICS})
    if changes:
        api(path, "PATCH", changes)
    final = current()
    if plan(final) or set(final["topics"]) != set(TOPICS):
        raise RuntimeError("Settings differ after update. Review the project.")
    final_path = "repos/" + final["full_name"]
    if head(final_path, "main") != sha or not check_ci(final_path, "main", sha):
        raise RuntimeError("Verify the final main branch and workflow.")
    print("Verified:", final["html_url"], SITE)
    settings = final["html_url"] + "/settings"
    print("Finish in Settings > Social preview > Edit. Select:", ROOT / PREVIEW)
    print("Settings:", settings)
    try:
        webbrowser.open(settings)
    except (OSError, webbrowser.Error):
        print("Open the settings URL manually.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply", action="store_true", help="Apply the owner's approved plan"
    )
    parser.add_argument(
        "--merge-reviewed", metavar="SHA", help="Approved full branch SHA"
    )
    args = parser.parse_args()
    try:
        run(args.apply, args.merge_reviewed)
    except (
        RuntimeError,
        OSError,
        ValueError,
        KeyError,
        subprocess.SubprocessError,
    ) as exc:
        sys.exit(
            f"Stopped: {exc}\nCheck the project before retrying. Completed steps persist."
        )
