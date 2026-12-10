# Waveleet implementation sessions

This file is the single index and record for Waveleet implementation sessions.
Session goals are kept in numbered order. Update each entry as work completes;
do not create separate session directories or session files.

## Session 1: bitstream format and spatial wavelet

**Status:** complete

Implemented:

- Separable 2D Haar transform and inverse.
- Separable 2D 5/3 LeGall transform and inverse.
- Odd-dimension edge padding and original-shape reconstruction.
- Versioned `WLET` coefficient-frame header.
- Fixed float32 coefficient payload serialization and validation.
- Round-trip tests for even, odd, and small arrays.
- Truncated and malformed-format tests.

Validation:

- 26 pytest tests pass.
- Source and test files compile.
- The Typer CLI help starts successfully.

## Session 2: embedded bitplane coder

**Status:** planned

Goals:

- Implement embedded coefficient/sign coding.
- Produce a byte-truncatable progressive payload.
- Decode valid prefixes at 10%, 25%, and 50% of the stream.
- Reconstruct complete frames with increasing detail.
- Reject malformed payload lengths and invalid coefficient bounds.

Tests should cover:

- Exact and inexact payload byte prefixes.
- Empty and truncated streams.
- Round trips over synthetic frames.
- Measured coefficient or pixel reconstruction error.

## Session 3: motion-compensated temporal lifting

**Status:** planned

Goals:

- Implement temporal lifting across frames.
- Add CPU-only block or feature-based motion estimation.
- Support motion-compensated prediction and update steps.
- Preserve a complete-frame fallback for poor motion matches.

Tests should cover:

- Stationary frames.
- Slow detailed motion.
- Fast motion.
- Frame-count and odd-dimension edge cases.

## Session 4: motion-aware rate-distortion allocation

**Status:** planned

Goals:

- Measure motion and subband error.
- Allocate stream budget across spatial and temporal subbands.
- Favor spatial detail for slow scenes and temporal detail for fast scenes.
- Produce deterministic allocation decisions for fixed inputs and seeds.

Tests should cover:

- Slow and fast synthetic profiles.
- Byte-budget boundaries.
- Degenerate and constant-motion sequences.
- Reproducible allocation outputs.

## Session 5: generated benchmarks and quality metrics

**Status:** planned

Goals:

- Benchmark slow and fast synthetic sequences.
- Measure PSNR, SSIM, and flicker.
- Compare Waveleet truncation results with per-frame reference coding.
- Record representative run outputs without committing generated data or media.

Tests should cover:

- Metric input validation.
- Truncation-point PSNR and SSIM calculations.
- Deterministic synthetic benchmark setup.

## Middle-of-stream damage

Middle-of-stream damage tolerance is deferred until the five initial sessions are
implemented and byte-prefix decoding is established.
