# Releasing honestsweep

This is the exact procedure the repository uses, as it works on `main`. It was written from
`.github/workflows/release.yml`, `.github/workflows/ci.yml`, `pyproject.toml`, `CHANGELOG.md`,
the git history and the one release so far (v0.1.0). Replace `X.Y.Z` with the new version.

## What happened for v0.1.0

1. A version-bump PR (`chore: release 0.1.0`, #11) changed four files: `pyproject.toml`
   (`version`), `src/honestsweep/__init__.py` (`__version__`), `docs/index.md` (the "alpha
   software (`0.1.0`)" note) and `CHANGELOG.md` (the heading got its date). It was merged to `main`.
2. An annotated tag `v0.1.0` was pushed on that merge commit.
3. The tag push started the `Release` workflow (`release.yml`, trigger `push: tags: ["v*"]`).
4. The `build` job ran `python -m build` on Python 3.12 and uploaded `dist/` as an artifact.
5. The `publish` job (`needs: build`, `environment: pypi`) paused until a required reviewer
   approved the deployment to the `pypi` environment.
6. After approval it downloaded `dist/` and uploaded it to PyPI with `pypa/gh-action-pypi-publish`
   using trusted publishing (OIDC, `id-token: write`). No API token is stored anywhere.
7. The release was then verified by installing from PyPI. No GitHub Release was created for v0.1.0 (only the tag exists).

What the workflow does now (added after v0.1.0, not yet exercised by a real tag): a `verify` job
sits between `build` and `publish` and must pass before the `pypi` approval prompt appears; after
`publish` succeeds, `smoke` runs the post-publish install test and `github-release` creates the
GitHub Release whose notes are the tag's `CHANGELOG.md` section (`.github/scripts/extract_changelog.py`). It still does not run lint (CI does).

## 1. Pre-release checklist

- [ ] `CI` is green on the `main` commit you will tag (Actions tab, or
      `gh run list --branch main --workflow CI --limit 3`). CI runs ruff and pytest on
      Linux (3.11 to 3.14), macOS and Windows (3.11 and 3.14) on pull requests, a reduced matrix on `main` pushes, the full OS x Python matrix weekly, plus a real-Ray job.
- [ ] The `Docs` workflow is green on `main`, or locally: `pip install ".[docs]" && mkdocs build --strict`.
- [ ] `CHANGELOG.md`: move the Unreleased notes under a new `## [X.Y.Z] - YYYY-MM-DD` heading
      with the real release date. The section must exist and be non-empty: it becomes the GitHub
      Release notes, and the `verify` job fails the release before publishing if it is missing
      (`python .github/scripts/extract_changelog.py vX.Y.Z` prints what will be used).
- [ ] Version bumped in **both** `pyproject.toml` (`version = "X.Y.Z"`) and
      `src/honestsweep/__init__.py` (`__version__ = "X.Y.Z"`). Nothing reads one from the other,
      so they can drift. Also update the version mentioned in `docs/index.md`
      (`grep -rn "0\.1\.0" docs README.md pyproject.toml src` shows stale ones).
- [ ] Open these changes as a `chore: release X.Y.Z` PR and merge it. Pull `main` afterwards.
- [ ] Build locally and check the artifacts (installs the `build` and `twine` tools in a scratch venv
      only; this does not upload anything):
      `python -m build && python -m twine check dist/*`. The wheel and sdist filenames must
      contain `X.Y.Z`.
- [ ] You can pass the `pypi` environment approval yourself (see below) and the PyPI trusted
      publisher is configured.

The `verify` job (`release.yml`, script `.github/scripts/check_release_version.py`) fails the
release before anything is uploaded unless: the tag `vX.Y.Z` equals `version` in `pyproject.toml`,
`honestsweep.__version__` and the "alpha software (`X.Y.Z`)" phrase in `docs/index.md`; `CHANGELOG.md` has a non-empty `## [X.Y.Z]` section; `dist/` holds
exactly the `X.Y.Z` sdist and wheel; `twine check --strict` passes; and the full test suite passes in a
clean venv against the installed wheel (not the checkout's `src/`). If it fails, nothing is on PyPI:
fix on `main` and move the tag only because no workflow has published from it.

## 2. Tagging

Tags that match `v*` trigger a real PyPI publish. A version published to PyPI can never be
uploaded again, even after deletion, so double-check before pushing the tag.

```bash
git checkout main && git pull --ff-only
git log -1 --oneline            # must be the release PR's merge commit
git tag -a vX.Y.Z -m "honestsweep X.Y.Z"
git show vX.Y.Z --stat | head   # confirm the commit and that pyproject.toml says X.Y.Z
git push origin vX.Y.Z
```

Use an annotated tag (`-a`), as v0.1.0 is (`git cat-file -t v0.1.0` prints `tag`). Push the single
tag by name rather than `--tags`.

## 3. Approving the environment deployment

1. Open the `Release` run (Actions tab, or `gh run list --workflow release.yml --limit 1`).
2. Wait for `build` to finish, then confirm the `dist` artifact has the expected `X.Y.Z` files.
3. On the run page, `publish` shows "Waiting": click **Review deployments**, tick `pypi`,
   and approve. Only people listed as required reviewers on the `pypi` environment can do this. At the
   time of writing the environment has one required reviewer and "prevent self-review" is off, so the
   maintainer can approve their own tag push.
4. Watch `publish` finish. If you do not want to publish, choose **Reject** and the run stops with
   nothing uploaded.

## 4. Post-release verification

Wait a minute or two for PyPI to index, then in a clean directory and venv:

```bash
python -m venv /tmp/hs-verify && source /tmp/hs-verify/bin/activate   # Windows: Scripts\activate
pip install --no-cache-dir "honestsweep==X.Y.Z"
python -c "import honestsweep; print(honestsweep.__version__)"       # must print X.Y.Z
pip show honestsweep | head -3                                       # Version: X.Y.Z
honestsweep --help
honestsweep --version
```

`honestsweep --version` also prints `honestsweep X.Y.Z`.

Then run a tiny study. The local backend starts worker processes, so the script **must** have an
`if __name__ == "__main__":` guard (without it Python raises
`RuntimeError: An attempt has been made to start a new process before the current process has finished its bootstrapping phase`).
Run it from an empty directory, since the ledger is written to `./.honestsweep/`:

```python
# smoke.py
import numpy as np
import pandas as pd
import honestsweep as hs


def main():
    data = pd.Series(np.random.default_rng(0).normal(size=300))
    study = hs.Study("smoke", data=data)

    @study.strategy
    def strat(data, k):
        return data * k

    res = study.run({"k": [1, 2, 3]})
    print(res.honest())


if __name__ == "__main__":
    main()
```

```bash
python smoke.py              # prints a "best Sharpe ... after 3 trials ..." verdict
honestsweep ls               # smoke   3 trials
honestsweep show smoke       # 3 ledger rows, 3 distinct trials, 0 failed
honestsweep report smoke -o report.html
```

Finally: the `github-release` job creates the GitHub Release automatically after publish
(`gh release create --verify-tag --notes-file`, with the `CHANGELOG.md` section for the tag as the
notes; the only job with `contents: write`). To change the notes afterwards:
`gh release edit vX.Y.Z --notes-file <file>`. If that job failed, create it by hand with
`gh release create vX.Y.Z --verify-tag --title "vX.Y.Z" --notes-file <file>`. Check the PyPI project
page renders the README.

## 5. When something goes wrong

**The publish job fails or is rejected.** Nothing is on PyPI if the upload step did not run, so
you can fix the cause and retry. Read the failing step first.
- `invalid-publisher` / "trusted publishing exchange failure": the PyPI trusted-publisher values do not
  match this run (see next section). Fix them on PyPI, then re-run the failed job from the Actions
  page ("Re-run failed jobs"); the tag does not need to move.
- "File already exists": that version was uploaded already. Do not retry, go to the next item.
- A build or code problem: delete the tag (below), fix on `main`, and re-tag the same version only if
  PyPI has no files for it. If any file reached PyPI, use a new version.

**A bad release shipped.** PyPI never accepts the same filename twice, even if you delete the
release, so the same version number cannot be fixed in place.
1. Yank the bad version on PyPI (project page, Manage, Releases, Options, Yank, with a reason). A yanked
   version is skipped by `pip install honestsweep` unless someone pins it exactly, which is what you
   want. Prefer yanking over deleting.
2. Fix on `main` through a PR, bump the **patch** version (`X.Y.Z+1`), update the changelog with a note
   about the yanked version, and release again with the full procedure above.
3. Mark the bad GitHub Release as pre-release or edit its notes to point at the fix.

**Deleting a tag or GitHub Release.** Only do this if nothing was published to PyPI, or to tidy a
yanked version, and do it deliberately because other people may have fetched the tag:

```bash
gh release delete vX.Y.Z          # only if a GitHub Release exists; add --cleanup-tag to remove the tag too
git push origin --delete vX.Y.Z   # remote tag
git tag -d vX.Y.Z                 # local tag
```

Never move a tag to a different commit after the workflow has published from it.

## 6. PyPI trusted-publisher configuration

PyPI (account or project, "Publishing", "Add a new publisher", GitHub) needs exactly:

| Field             | Value                                  |
| ----------------- | -------------------------------------- |
| PyPI project name | `honestsweep`                          |
| Owner             | `VirTrivedi`                           |
| Repository name   | `HonestSweep`                          |
| Workflow name     | `release.yml`                          |
| Environment name  | `pypi`                                 |

The owner and repository are the values `gh repo view --json nameWithOwner` reports
(`VirTrivedi/HonestSweep`, note the capitalisation of the repository name). On GitHub the `pypi`
environment (Settings, Environments) must exist with at least one required reviewer. For a project that
does not yet exist on PyPI, add it as a "pending publisher" with the same values.

## 7. Open items that affect releases

Checked against GitHub when this file was written; re-check before relying on them
(`gh pr view N --json state`).

- If merged: PR #44 (add lower bounds to runtime dependencies). Until it merges, `pyproject.toml`
  declares runtime dependencies with no lower bounds, so an install can resolve very old versions of
  pandas, numpy and friends.
- If merged: PR #13 (post-publish smoke test, Dependabot, Python 3.14). It adds a smoke job after
  publishing; once merged, check that job in the Release run in addition to the manual
  verification above, and update this file to match what the job actually does.
- If merged: PR #42 (minimum dependency versions workflow and proposed lower bounds). It adds a CI job
  that tests the lowest supported dependency versions; once merged, require it to be green in step 1.

All three were open (not merged) when this file was written, so none of them is part of the
current procedure.
