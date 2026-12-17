# AGENTS.md

## Core Principles (CRITICAL)

**Less is more. The simplest solution is the best solution.** The action hierarchy for every change: **Delete > Replace > Add**.

1. **Solve at the owner**: Put behavior in the code path that owns or observes it. For fixes, never guard a symptom with a staleness check, initialization flag, skip-first-call branch, or `try/except` around broken logic; relocate the trigger and delete the wrong path. For features, extend the existing owner rather than creating a parallel abstraction.
2. **Search and reuse first**: Search the whole repository before creating a feature, component, helper, workflow, or utility. Reuse or adapt what exists, consolidate in-scope duplication in the shared owner, and delete duplicate paths. Three similar lines beat a helper nobody else calls.
3. **Delete and modify existing code before creating new code**: Bugfixes are net-negative by default unless deletion and relocation are demonstrably impossible. A new file must first prove it cannot fit cleanly in an existing owner.
4. **Keep scope minimal**: Implement only the simplest complete solution. Avoid impossible-state handling, speculative flags, compatibility shims, policy scaffolding, and unrelated cleanup. Tests are out of scope by default — rely on existing coverage and focused validation; only an uncovered, high-risk regression path justifies minimal new test code.
5. **Ship zero-regression, production-ready changes**: Understand what you remove instead of retaining broken code as insurance. Remove unused imports, functions, types, files, and comments; run relevant cleanup checks; and thoroughly debug and validate the changed owner. Do not break existing features or workflows unless the PR intentionally removes them with evidence.

**Review gate:** for every addition, the reviewer decides whether deleting or changing existing code would have fixed the problem instead — if it would, that is a blocking finding. A missing or thin PR description is never itself a finding.

NEVER push to `main`. NEVER force push. Always start work in a new git worktree (`git worktree add`) on a feature branch and open a PR — never edit the primary checkout directly, it may hold in-flight work.

## PR Workflow

After opening a PR:

1. Wait for the automated PR review and auto-format commit from Ultralytics Actions (`format.yml`), then pull and address every finding.
2. Review the full diff in-session against the Core Principles, performance, and the review gate above, then batch the fixes into one commit and push. After each round of bot or human commits, pull and resume the same reviewer on `<last-reviewed-sha>..HEAD` plus anything that delta could have invalidated. Repeat until the local head matches the live head.
3. Hand off or merge only on a clean final pass: one cold full-diff review returning LGTM with no findings, on a head that is still live at merge time.
4. Never fight other commits: Ultralytics Actions pushes auto-format and header commits, and multiple users may work on the same PR. `git pull --rebase` before pushing; never reset or revert commits you did not author.
5. After the PR merges, clean up: remove local worktrees and branches for it, then `git checkout main && git pull`.

## Commands

```bash
uv pip install -r requirements.txt                                         # beautifulsoup4, requests, pandas for utils/
python utils/check_image_sizes.py DOWNLOAD_DIR WEBSITE                     # flags images > 750 KB, as links.yml runs it per site
uvx --from ultralytics-actions --with codespell ultralytics-actions-format # the bot's exact Ruff, Prettier and codespell pass
```

- There are no tests and no site build. PR CI is `links_local.yml` (frontmatter YAML check, then lychee over every repo `*.md`/`*.html` against the live web, so a dead URL fails the PR) plus Ultralytics Actions in `format.yml`.

## Where to look

- Model comparison pages → `docs/en/compare/` (`index.md` hub plus one `<a>-vs-<b>.md` page per pair); the only content in this repo.
- Published-site QA (links, spelling, image sizes for www/docs/academy/handbook) → `.github/workflows/links.yml` + `utils/check_image_sizes.py`.
- Repo link and frontmatter checks → `links_local.yml`; production deploy hook on `main` pushes → `publish.yml`; lychee URL ignores → `.lycheeignore`.

## Conventions

- Compare pages share one shape: YAML frontmatter (`title`, `comments: true`, `description`, `keywords`; the `index.md` hub omits `title`), a `<benchmark-chart models="YOLO27,YOLO26"></benchmark-chart>` whose chart the publisher renders (omit `models` on the hub), and benchmark tables where **bold** marks the better value. `{ .md-button }` model links go to platform.ultralytics.com only for YOLO26, YOLO11, YOLOv8 and YOLOv5 (the models with Platform pages) and to docs.ultralytics.com or GitHub otherwise.
- Prettier formats Markdown under `docs/` with `--tab-width 4` (nested list items indent 4 spaces); Ultralytics Actions auto-commits formatting and license headers to PRs.
- The bot-protected-domain `--exclude` regex and `--accept` codes are duplicated verbatim in the three lychee calls (one in `links.yml`, two in `links_local.yml`) and must stay in sync; the second `--exclude` in each workflow is workflow-specific.

## Pitfalls

- Production merges this repo with `docs/en/` from `ultralytics/ultralytics` and runs `zensical build --strict`; relative links may resolve only in that combined tree, and frontmatter that is not valid YAML (e.g. an unquoted `: `) breaks the whole build.
- `links.yml` failures come from rendered pages on all four sites, mostly content that lives in other sources; fix the page's source, not this repo, unless the link is in `docs/en/compare/`.
- The link checks (`links.yml`, `links_local.yml`) and `download_websites.yml` hit the live network by design; `format.yml` does not; bot-protected domains are handled by the shared exclude regex, accept codes and `ultralytics/actions/retry` wrappers, so expect occasional flakes.
- `tag.yml` is manual-only and gated to `glenn-jocher`; there is no version file or package publish.
