.PHONY: help sync install test check lint typecheck style generate reference-video

FFMPEG ?= ffmpeg
FPS ?= 24
VIDEO_SECONDS ?= 10
CRF_VALUES ?= 18 28 38
CRF_OPTIONS = $(foreach crf,$(CRF_VALUES),--crf $(crf))

help:
	@echo "Available commands:"
	@echo "  make sync    Sync dependencies from uv.lock"
	@echo "  make install Alias for sync"
	@echo "  make test    Run the test suite"
	@echo "  make check   Compile source and test files"
	@echo "  make lint    Check lint and formatting with Ruff"
	@echo "  make typecheck Run static type checks with ty"
	@echo "  make style   Run Ruff and ty checks"
	@echo "  make generate        Generate both 10-second synthetic PNG sequences"
	@echo "  make reference-video Encode multiple lossy reference videos"

sync:
	uv sync --locked --extra dev

install: sync

test:
	uv run --locked --extra dev pytest

check:
	uv run --locked --extra dev python -m compileall -q src tests

lint:
	uv run --locked --extra dev ruff check src tests
	uv run --locked --extra dev ruff format --check src tests

typecheck:
	uv run --locked --extra dev ty check src tests

style: lint typecheck

generate:
	uv run --locked waveleet generate --profile both --duration-seconds "$(VIDEO_SECONDS)" --fps "$(FPS)"

reference-video:
	uv run --locked waveleet encode-reference --profile both --ffmpeg "$(FFMPEG)" --duration-seconds "$(VIDEO_SECONDS)" --fps "$(FPS)" $(CRF_OPTIONS)
