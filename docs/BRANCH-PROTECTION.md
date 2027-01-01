# Branch protection for `main`

Owner settings for `coryord15-ship-it/anychip`. These are not applied
automatically.

## Ruleset / branch protection on `main`

- Require a pull request before merging
- Require approvals (CODEOWNERS: `@coryord15-ship-it`)
- Require these status checks, exact names:
  - `pytest (3.10)`
  - `pytest (3.12)`
  - `validate-suggestions (3.10)`
  - `validate-suggestions (3.12)`
  - `data-validate`
- Block force pushes
- Block deletions
- Require approval for first-time contributors' workflow runs
  (Settings → Actions → General → Fork pull request workflows from
  outside collaborators: require approval for first-time contributors)

## Code scanning and supply chain

- Enable CodeQL (workflow `.github/workflows/codeql.yml`, job name `analyze`)
- Enable Dependabot alerts and security updates (`.github/dependabot.yml`)
- Enable secret scanning
- Enable secret scanning push protection

## Workflow rules already in the tree

- Data validation uses `pull_request`, never `pull_request_target`
- Submission Action permissions: `contents: write`, `pull-requests: write`,
  `issues: write` only
- Submissions are JSON data only; contributor code is never checked out
