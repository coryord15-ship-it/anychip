# Repository settings the owner must click on

Create a **separate public GitHub repository** and copy this
`matrix-repo-template/` tree into it. Then apply every setting below.
These clicks are the owner's step; this scaffold cannot flip them.

## Branch protection / rulesets on `main`

1. Settings → Rules → Rulesets (or Branches → Branch protection).
2. Target `main`.
3. Require a pull request before merging.
4. Require review from Code Owners (`CODEOWNERS` is `@coryord15-ship-it`).
5. Require status checks to pass:
   - `submissions / validate`
   - `fixture-matrix / fixtures`
   - `codeql / analyze`
6. Do **not** allow force pushes.
7. Do **not** allow deletions of `main`.
8. Block bypassing the rules unless the owner explicitly needs a
   one-time recovery.

## Secret scanning + push protection

1. Settings → Code security.
2. Enable Secret scanning.
3. Enable Push protection.

## Dependabot alerts

1. Settings → Code security.
2. Enable Dependabot alerts.
3. Enable Dependabot security updates.
4. `/.github/dependabot.yml` already covers `pip` and `github-actions`.

## Private vulnerability reporting

1. Settings → Code security.
2. Enable Private vulnerability reporting.

## GitHub Pages from Actions

1. Settings → Pages.
2. Build and deployment → Source: **GitHub Actions**.
3. Do not use a `gh-pages` branch deploy from a personal token.
4. The `rebuild-matrix` workflow publishes `docs/` after a merge to
   `main`.

## Actions permissions

1. Settings → Actions → General.
2. Allow GitHub-owned and pinned third-party actions.
3. Workflow permissions: read repository contents by default.
4. **Never** add a self-hosted runner to this public repository.

## After the first push

1. Confirm CodeQL, Dependabot, and submission checks appear on a test PR.
2. Confirm Pages deploys from the `rebuild-matrix` workflow.
3. Keep fixture files labelled **FIXTURE DATA**.
