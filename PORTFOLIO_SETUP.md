# WaferScope · owner setup

This guide is for **ezero3**. Use a clean checkout of
`ezero3/fdl-project` on `feature/portfolio-ready`.
Python 3.9 or later, Git and GitHub CLI signed in to github.com are sufficient.
The [script](apply_portfolio.py) needs no training data or Python packages.

## One request for Codex

After reading the plan, the repository owner can give Codex this instruction:

> Follow PORTFOLIO_SETUP.md. Review the script and run the read-only checks.
> Show me the exact fast-forward and ask me to approve its SHA before applying it.
> Once approved, apply the plan, wait for main CI, then finish the settings. Use the supplied image for Social preview.
> Verify the public result and report anything left for me to do.

Reading this guide alone does not grant permission to apply changes. If asked
only to review, stop after the dry run. Never request tokens or account passwords.

## What changes

- Advance `main` from `1efbdb2e3043d29bf5425eec4afcf300cfd0e751` to the exact
  approved tip of `feature/portfolio-ready`. This publishes the entire reviewed
  branch, including code, tests, documentation and demo sources. The update
  preserves commit history, creates no new commit and never forces a push.
  Review the relationship with PR #20 first. Check its status after the update
  and leave any other branches untouched.
- Rename `fdl-project` to **wafer-classification**.
- Set the website to [the interactive project](https://simone-ragusini.trail-seahorse.workers.dev/en/projects/wafer-classification).
- Use this description — Deep learning for semiconductor wafer maps. Compare two models in your browser and explore results across nine classes on the WM-811K dataset.
- Set exactly these 12 topics — `deep-learning`, `computer-vision`, `semiconductor`, `wafer-map`, `wm-811k`, `image-classification`, `pytorch`, `resnet`, `convnext`, `vision-transformer`, `gradcam`, `onnx`.
  This replaces the existing list, dropping `experiments` and `fine-tuning`.
- Set the [approved social preview](docs/assets/social-preview.png) in GitHub Settings.

Keep licensing, visibility, permissions, protection rules, deployments, local
remotes, personal profiles and external posts unchanged. Do not delete branches,
close pull requests manually or publish additional commits.

## 1. Review in the repository root

Check the owner, repository ID **1348417339**, branch, working tree and revision.
If a checkout has unrelated changes, preserve them and use a separate clean checkout.
If authentication is missing, let the owner sign in using GitHub CLI.

```sh
gh auth status --hostname github.com
git status --short --branch
git rev-parse HEAD
git diff --stat 1efbdb2e3043d29bf5425eec4afcf300cfd0e751 HEAD
git log --oneline 1efbdb2e3043d29bf5425eec4afcf300cfd0e751..HEAD
python apply_portfolio.py
```

Read the script, inspect the preview and compare the planned values above.
The dry run checks the remote identity, existing settings, image digest, local
revision and the GitHub Actions push run for that revision. Review the printed
workflow link and both Python jobs. Wait if the workflow is still running.
Inspect the actual diff, including workflow changes. Show the owner the base,
full tip SHA and commit count. Obtain approval for this specific fast-forward
and the listed settings. If either tip moves, stop and reassess the change.

## 2. Apply only as the owner

Replace `APPROVED_SHA` below with the reviewed 40-character commit ID.

```sh
python apply_portfolio.py --apply --merge-reviewed APPROVED_SHA
```

The script waits up to about 20 minutes for the push workflow on the new
main revision before changing any metadata. If GitHub requires a pull request,
stop and report the restriction. Never bypass it. If the run fails, report
the new main SHA and CI link, and leave the settings untouched.

The updates are separate API requests. A failed operation may leave earlier
steps in place. Inspect the live state, rerun the dry run and retry the approved
command only when the original conditions still hold. If the name is taken or
an unexpected value is present, ask the owner before changing the plan.
Do not reset history, roll back other work or pick a different name automatically.

## 3. Social preview and verification

1. Open Settings → General → Social preview on the renamed repository.
   The script prints the settings URL and absolute PNG path and tries to open
   the page. With an authorized browser session, choose Edit → Upload an image
   and select `docs/assets/social-preview.png` (1280 × 640). If already correct, leave it.
   If interactive upload is unavailable, give the owner the path and URL.
2. Reload Settings and visually compare the saved preview with the approved PNG.
   Check the repository as a visitor. Verify the exact name, description, website,
   topics, README images and first two links. Open the interactive project and
   check the link back to GitHub. Verify the old repository URL still redirects.
3. Check the latest main revision and green Actions run. Report the new URL,
   main SHA, workflow URL, preview status and any remaining redirects.
   Flag old absolute links for a separate follow-up, including
   `demo/src/index.html`.
   Leave the portfolio deployment and social profiles to their maintainers.
