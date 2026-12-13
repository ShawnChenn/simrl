---
name: issue
description: Draft, create or update a GitHub bug report or feature request for verl or its SimRL fork.
---

Select the target repository using [AGENTS.md](../../../AGENTS.md). For a draft, return the proposed issue without publishing it.

### 1. Gather Context

Read the following to understand available issue types and their required fields:

- [`bug-report.yml`](../../../.github/ISSUE_TEMPLATE/bug-report.yml)
- [`feature-request.yml`](../../../.github/ISSUE_TEMPLATE/feature-request.yml)

If updating an existing issue, read its current title, body, labels, and comments first.

### 2. Determine Issue Type

Based on the user's description, select the appropriate template:

- **Bug report** ([`bug-report.yml`](../../../.github/ISSUE_TEMPLATE/bug-report.yml)) — something is broken or behaves unexpectedly
- **Feature request** ([`feature-request.yml`](../../../.github/ISSUE_TEMPLATE/feature-request.yml)) — a new capability or enhancement
- **Blank issue** — if neither template fits

### 3. Compose the Issue

Fill in the template fields based on information from the user and the codebase. For bug reports, `python scripts/diagnose.py --environment 0` skips environment variable values. Review output for secrets and private paths before sharing relevant details.

When updating, ensure the title and body still accurately reflect the current state of the issue.

### 4. Check for Duplicates

Search for existing issues before creating one. Set `repo` to the selected `owner/repository`.

```
gh issue list --repo "$repo" --state open --search "<keywords>"
```

If a duplicate exists, inform the user instead of creating a new one.

### 5. Create or Update the Issue

- For creation, consider `good first issue` or `call for contribution` for straightforward tasks when those labels exist in the target repository.
- For updates, preserve unrelated edits and labels.

Return the issue URL when done.
