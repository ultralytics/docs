# AGENTS.md

## Core Principles

**Delete > Replace > Add.** The best change removes code, the next best edits what exists, and new code is the last resort, because every line kept costs review, maintenance and runtime. Duplicated code, and work spent improving code that should not exist, are our most common failures. Apply these to code you write and to code you review:

1. **Question it first.** Reason from first principles, not from the code or request as given: what real problem does this solve, and what breaks without it? Never optimize, extend or fix something that should not exist. When it solves no real problem for anyone, outside users included, delete it if it is in scope, otherwise say so before building on it.
2. **Deduplicate: modify existing code before adding new code.** Most duplication is new code written where existing code should have changed. Before adding a function, component, route, setting, workflow or file, search the whole repository for code that already does the job or nearly does it. Search for what the code does (the calls, constants, messages and strings it would contain), because a copy rarely has the same name. Then change that code to cover the new case: add a parameter or hook, or extract the shared part and call it from both places. Never copy a function, parent method or component to change one step, and never paste the same block into several places. When you add a shared owner, move every existing copy to it and delete the old code in the same PR. When the same change belongs in two copies, merge them first. Before opening a PR, compare every addition with the rest of the diff and with existing code outside it, and merge any copies. Keep two similar pieces only when they must behave differently, cannot share code, or merging them would leave more code, never because merging them is more work.
3. **Fix causes, not symptoms, without growing the code.** Change the code that causes the problem instead of hiding it behind a guard, flag, retry or `try/except`, or keeping two copies of state in sync. A bug fix should add no net lines of code, not counting docs and comments: correct the faulty lines, or delete what made the bug possible. If it cannot, add the fewest lines that solve it, and be able to say what breaks without each one.
4. **Keep it small: every line must earn its place.** Build the simplest complete solution to the problem at hand: no speculative options, compatibility shims, helpers with one caller, handling for states that cannot occur, or unrelated cleanup. There is no fixed line limit, but the more code a PR adds, not counting docs and comments, the stronger its reason must be for why it cannot be smaller. Add a test only for a high-risk path that existing tests miss.
5. **Keep it fast.** Do not add latency, memory, network calls, bundle size or cost that the result does not need. Look for repeated work, extra requests and queries, and sequential calls that could be batched. When you touch a hot path or claim a speedup, measure the complete operation before and after, and drop an optimization that does not earn its code.
6. **Ship it working.** Keep existing behavior unless removing it is the point of the change and the evidence shows nobody needs it. Run the real changed path, but never against production, remove everything the change leaves unused, and say what you did not verify.

**Review gate: duplication comes first, before looking for bugs.** Take each function, method, component, route, script and block of several lines the diff under review adds, one by one but with the searches batched, and search for its twin as principle 2 describes: in the rest of its file and parent class, elsewhere in the diff, and in the rest of the repository. Report every twin as a blocking finding, with the other copy's `file:line` and the change that leaves one owner, unless the code shows that a principle 2 exception applies. Then ask whether each addition should exist at all, whether deleting or modifying existing code would have been enough, and whether it makes anything measurably slower than the result needs. Those are blocking findings too, never suggestions. Judge the code, not the PR's title or description: they may be missing, outdated or wrong, and that is never a finding.

**Follow-up reviews finish a review, they do not start it over.** Check that earlier findings are settled, then review everything that changed since the last review as strictly as the first time, including fixes the reviewer asked for. On code that was already reviewed, raise something new only if it is HIGH or CRITICAL. Accept a maintainer's decision, and any rejection that holds up in the code. In every review, give the smallest fix for each finding, preferably one that deletes or changes lines, and never ask for a guard, option, test or abstraction that the problem does not need.

## PR Workflow

Work on a feature branch in a new git worktree (`git fetch origin main && git worktree add --no-track ../<name> -b <branch> origin/main`), because the primary checkout may hold in-flight work. Read your full diff against the Core Principles and fix what you find, then open a PR. Never push to `main` and never force-push. After opening a PR:

1. **Wait for the `actions` check and the review**, then pull. The check pushes an auto-format commit when needed. `UltralyticsAssistant` posts the opening review, except on PRs opened by bots or by that account. Every push runs the check, so a green check does not mean that a review you requested has arrived: look for the review itself.
2. **Handle every finding**, from `UltralyticsAssistant` and from people, suggestions included. Check each one against the code and the Core Principles first, since reviewers can be wrong:
   - **Accept:** fix it at its owner, everywhere it applies, push all fixes together, and reply with the commit.
   - **Reject:** reply with the evidence. Reject a finding whose fix would add code for a case that does not happen.
   - **Do not let fixes grow the PR.** Look first for the fix that deletes or changes code. When a round of fixes adds more code than it removes, ask whether the code that attracts the findings should exist at all.

   Reply in the finding's own thread and resolve it, or in the PR discussion if it has no thread. When you reject a person's finding, leave it for them to resolve. Silence is not an answer: the next review reads those replies.

3. **Request a new review** (`gh pr edit <number> --add-reviewer UltralyticsAssistant`) once your fixes are pushed, your replies are posted and the `actions` check for that push has finished, because a push does not start one. Then repeat from step 1. Skip it on that account's own PRs, when its last review left nothing blocking open on the live head, or when no commit or reply followed that review. Make **at most 3 requests per PR**, counting everyone's. Never flip code back and forth between findings: keep the version that fits the Core Principles and say why in the thread. Handle the last requested review like the others, then stop requesting. If a serious finding is still open, the approach is usually wrong: reconsider the change from principle 1, and comment on the PR with what is open and what you recommend, for a maintainer to decide.
4. **Read the full diff once more** against the Core Principles, or have a fresh agent do it when the automated review failed or did not run. Call the PR ready, or merge it, only when that read is clean on the live head, checks pass, every finding is answered, and no serious finding or person's objection is open.
5. **Share the branch.** Bots and people push to it too: `git pull --rebase` before pushing, and never reset or revert commits you did not author.
6. **Clean up after the merge:** remove the PR's worktree and branch, and fast-forward local `main` if nobody is working in it.

## What lives here

- This repository owns the model comparison pages in `docs/en/compare/` and the checks that run daily against the published websites. Every other page of docs.ultralytics.com is in [`ultralytics/ultralytics`](https://github.com/ultralytics/ultralytics) under `docs/`, and the navigation is in its root `mkdocs.yml`.
- Every merge to `main` goes live: `publish.yml` triggers the central publisher, which clones `main` of both repositories and renders the site. There is no site build here.
- `zensical build --strict` does not run in production. It is the docs check of `ultralytics/ultralytics`, which clones `main` of this repository on every PR there, so a page that fails it blocks the PRs of another repository. To test a branch from here first, run `python docs/build_docs.py` in a checkout of that repository, with the repository and branch in its `prepare_docs_markdown` pointed at your worktree.
- PR checks here cover only frontmatter syntax and external `https` links. Relative links and anchors are not checked until the build above.

## Comparison pages

- **Renaming or deleting a page breaks production** while `mkdocs.yml` in `ultralytics/ultralytics` still lists it. Remove the entry there first. A new page goes the other way round: merge it here, then add its entry. Every ordered pair of models has its own page (`a-vs-b.md` and `b-vs-a.md`), all linked from `index.md`.
- **Benchmark numbers come from `docs/model_data.py` in `ultralytics/ultralytics`**, which also draws the chart. The tables here are copies: the row of one model variant is the same on all 24 pages that show it. Change the source first, then every copy, the bold for the better value, and the sentences that quote the number.
- The names in `<benchmark-chart models="YOLO11,YOLO26"></benchmark-chart>` are the keys of that file. A name that is not a key is left out of the chart without an error.
- The same claim is usually repeated on dozens of pages. Search the whole folder and correct every copy, as reviews keep finding the ones left behind.
- YOLOv5 rows show the original YOLOv5, not the YOLOv5u checkpoints that the package and Ultralytics Platform use, so they stay without a link. EfficientDet rows keep their native input sizes (512 to 1536), not 640.
- YOLO26 uses NMS by default. Its NMS-free head is optional (`nms=False`), and the benchmarks use the default head.
- A speed claim names both variants and the hardware, for example YOLO26n against YOLO11n on CPU. A bare "37% faster" reads as a claim about the other model on the page.
- Describe workloads and what to measure. Do not write promotional text or tell readers which model to buy. "Learn more" buttons link only to Ultralytics pages: Platform for YOLO26, YOLO11, YOLOv8 and YOLOv5, the docs for YOLOv6, YOLOv7, YOLOv9 and YOLOv10. Other models have reference links but no button.
- Ultralytics URLs have no trailing slash.

## Website checks

- `links.yml` reads the published pages of four websites, so most failures are in content that other repositories or the website CMS own. Correct the page there, not the check.
- Before you add an exception, open the live page and the link. Close the matter without a change when the page is already corrected, and never exclude a link that is really dead. Exceptions are for two cases:
  - A site that loads in a browser but rejects CI: add its domain to the `--exclude` pattern. Do not accept its status code, because `--accept` applies to every site. Both values appear in three lychee calls (one in `links.yml`, two in `links_local.yml`) and must stay identical.
  - A real name that codespell flags: exempt the exact phrase in `--ignore-multiline-regex` when the single word could also be a typo, otherwise add it to `--ignore-words-list`.
- `Download Website` continues on error on purpose: `wget` fails when any single page does, and the checks must still run on the rest.

## Commands

```bash
uvx --from ultralytics-actions --with codespell ultralytics-actions-format # the bot's exact formatting and spelling pass
```
