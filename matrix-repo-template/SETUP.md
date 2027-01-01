# Owner setup checklist

The AnyChip tree ships this directory as a starter. Create a **separate
public GitHub repository**, copy these files to its root, and enable
the settings below. Nothing in this checklist is applied automatically.

## When the public repo may open

The public matrix repo opens **only after** the fresh full battery
run records exist to fill its first rows. Owner decision: rerun
fresh, all reports at once, rebuild in one move. Do not open the
public repo on fixture rows or on a partial older session.

Until those records exist, keep this starter in the AnyChip tree.

## Create the repository

1. Wait until the fresh full battery run records exist (see above).
2. Create a new **public** GitHub repository (suggested name:
   `anychip-matrix`).
3. Copy the contents of `matrix-repo-template/` to the new repo root
   (including `.github/`).
4. Push `main`.

## Settings the owner must enable

### Branch ruleset on `main`

- Require a pull request before merging
- Require review from CODEOWNERS (`coryord15-ship-it`)
- Require status checks: `validate submissions` and `codeql`
- Block force pushes
- Block deletions

### Secret scanning

- Enable secret scanning
- Enable push protection

### Dependabot

- Enable Dependabot alerts
- Enable Dependabot security updates
- `dependabot.yml` already covers pip and github-actions

### Private vulnerability reporting

- Settings → Code security → Private vulnerability reporting: **on**

### GitHub Pages

- Settings → Pages → Build and deployment → Source: **GitHub Actions**
- Do not use a `gh-pages` branch deploy from a workflow that runs
  untrusted pull-request code

## Runners

Use **GitHub-hosted runners only**. Never attach a self-hosted runner
to this public repository. A self-hosted runner on a public repo can
execute attacker-controlled workflow changes.

## Workflow rules already in the starter

- Validation runs on `pull_request`, never `pull_request_target`
- Validation `permissions: contents: read`
- Actions pinned to full commit SHAs
- Submissions are JSON data only

## After the first merge

`rebuild-matrix.yml` rebuilds Markdown + HTML on push to `main` and
publishes Pages from Actions. Until real signed submissions land, the
matrix is built from fixture submissions labelled **FIXTURE DATA**.
