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

- `format.py`: bitstream headers, serialization, and format validation.
- `spatial.py`: 2D wavelet transforms and inverses.
- `bitplane.py`: embedded coefficient coding and truncation behavior.
- `temporal.py`: temporal lifting and motion compensation.
- `rate_control.py`: motion-aware rate-distortion decisions.
- `metrics.py`: PSNR, SSIM, and flicker measurements.
- `synthetic.py`: deterministic synthetic test sequences.
- `gui.py`: PyQt desktop widgets and application startup.
- `cli.py`: only command wiring and user-facing file/process orchestration.

Do not place codec algorithms or unrelated business logic in CLI functions.

## Implementation workflow

1. Inspect the relevant module, tests, README section, and Makefile target.
2. State or choose a small session goal and implement it surgically.
3. Prefer tests that verify measurable behavior rather than constants or imports.
4. Use focused round-trip, edge-case, and truncation tests.
5. Update directly related README and Makefile documentation.
6. Run the smallest relevant test command, then the full suite when the change
   affects shared code.
7. For every major code change, run the `style-check` skill and make
   sure `make style` passes before reporting completion.
8. Never claim FFmpeg, H.264, or external-tool validation unless it was actually
   run in the current environment.

## Validation commands

```sh
uv sync --locked --extra dev --extra gui
uv run --locked --extra dev --extra gui pytest
uv run --locked --extra dev --extra gui python -m compileall -q src tests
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
