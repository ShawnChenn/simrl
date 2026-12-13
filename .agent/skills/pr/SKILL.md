---
name: pr
description: Draft, create or update a pull request for verl or its SimRL fork using the project template and contribution policy.
---

Apply the repository selection, duplicate checks and human review requirements in [AGENTS.md](../../../AGENTS.md) before proposing a PR. For a text draft, return the title and body without pushing or publishing.

### 1. Gather Context

Review the full branch diff against the target base branch and read both files.

- [`CONTRIBUTING.md`](../../../CONTRIBUTING.md)
- [`PULL_REQUEST_TEMPLATE.md`](../../../.github/PULL_REQUEST_TEMPLATE.md)

If a PR already exists for this branch, also read its current title, body, and review comments.

### 2. Compose PR Title and Body

Follow the PR template for the title and body. Include the duplicate search evidence, test commands and results, and AI assistance disclosure required by AGENTS.md. Only check completed items.

When updating, ensure the title and body still accurately reflect **all** changes on the branch, not just the latest commit.

Use GitHub-flavored Markdown. Keep each paragraph and list item on one logical line, separating blocks with blank lines. Check the final source for awkward splits around issue references and list items.

### 3. Pre-submit Checks

Run pre-commit and fix any issues before creating or pushing.

### 4. Create or Update the PR

- For creation, target `main` by default unless the user specifies otherwise.
- For updates, preserve edits made directly on GitHub. Push commits only when the user has authorized a push.

Return the PR URL when done.
