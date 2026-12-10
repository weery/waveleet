---
name: style-check
description: Run the project's Ruff and ty checks with `make style` after a major code change. Use for feature work, bug fixes, dependency or configuration changes, and multi-file refactors before reporting completion.
---

# Waveleet style and type checks

Run this skill at the end of each major code change, after implementation and
focused tests are complete.

1. From the repository root, run `make style`.
2. If a check fails, inspect the diagnostics and fix issues caused by the change.
   Do not suppress a diagnostic or weaken project checks just to get a pass.
3. Rerun `make style` after fixes.
4. Report whether Ruff lint, Ruff formatting, and ty completed successfully. If
   the command cannot run, report the specific error rather than claiming success.

Use the existing project Make target; do not replace it with a different
formatter, linter, or type checker.
