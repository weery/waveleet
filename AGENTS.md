# Waveleet agent instructions

## Project purpose

Waveleet is an experimental Python/NumPy video codec with a progressive,
truncatable bitstream. Preserve the project goal of competitive quality on
slow-motion synthetic scenes while remaining CPU-only and dependency-light.

The session roadmap and completion record are maintained in
`docs/README.md`.

Follow session order unless the user explicitly changes scope.

## Engineering constraints

- Keep the public Python package under `src/waveleet/`.
- Use Python 3.10-compatible syntax and NumPy.
- Use `uv` for environment and package management. Do not add pip, Poetry,
  Conda, or other package-manager instructions as replacements.
- Keep `pyproject.toml` and `uv.lock` synchronized when dependencies change.
- Use the existing src-layout, Typer CLI, Pillow, NumPy, and pytest patterns.
- Preserve CPU-only behavior. Do not introduce Rust, GPU, or native acceleration
  during the initial implementation sessions.
- Keep synthetic data deterministic through explicit seeds.
- Defer middle-of-stream damage tolerance unless the user requests it.
- Keep the format extensible and versioned. Test malformed and truncated input.

## Module responsibilities

- `core/format.py`: bitstream headers, serialization, and format validation.
- `core/spatial.py`: 2D wavelet transforms and inverses.
- `core/bitplane.py`: embedded coefficient coding and truncation behavior.
- `core/temporal.py`: temporal lifting and motion compensation.
- `core/rate_control.py`: motion-aware rate-distortion decisions.
- `core/metrics.py`: PSNR, SSIM, and flicker measurements.
- `core/synthetic.py`: deterministic synthetic test sequences.
- `gui/main.py`: PyQt desktop widgets and application startup.
- `gui/runner.py`: GUI process and timestamped log orchestration.
- `cli/`: command wiring and user-facing file/process orchestration.
- `app/`: FastAPI application and HTTP interface.

Do not place codec algorithms or unrelated business logic in CLI functions.

## Implementation workflow

1. At the start of each new task, follow
   [the log investigation skill](.github/skills/log-investigation/SKILL.md).
   Report a proposed fix for any actionable stack trace, but do not implement
   that fix unless the user separately requests it.
2. Inspect the relevant module, tests, README section, and Makefile target.
3. State or choose a small session goal and implement it surgically.
4. Prefer tests that verify measurable behavior rather than constants or imports.
5. Use focused round-trip, edge-case, and truncation tests.
6. Update directly related README and Makefile documentation.
7. Run the smallest relevant test command, then the full suite when the change
   affects shared code.
8. For every major code change, run the `style-check` skill and make
   sure `make style` passes before reporting completion.
9. Never claim FFmpeg, H.264, or external-tool validation unless it was actually
   run in the current environment.

## Validation commands

```sh
uv sync --locked --extra dev --extra gui --extra api
uv run --locked --extra dev --extra gui --extra api pytest
uv run --locked --extra dev --extra gui --extra api python -m compileall -q src tests
make test
make check
make style
```

Use Make targets for common project operations, but keep package changes verified
through direct `uv` commands too.

## Documentation and reporting

- Update [README.md](README.md) when behavior or public CLI usage changes.
- Use Windows-style paths in terminal commands and path examples on this machine.
- Report the exact test or validation result and any environment limitation.
- Do not leave generated data, temporary sequences, or FFmpeg output in the
  source tree unless the user explicitly requests a persistent artifact.
