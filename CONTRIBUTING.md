# Contributing

Thanks for considering a contribution to `opencv-rust`. The project is a
from-scratch Rust reimplementation of OpenCV's core C++ API; contributions
should keep that spirit.

## Ground rules

- All code, comments and documentation are written in English.
- Every public item needs a `///` doc comment.
- Every public function needs unit tests in a `#[cfg(test)] mod tests` block.
- Integer arithmetic must saturate (`Scalar` helpers), never wrap or panic.
- New modules depend on `opencv-core` only, unless file/system access is
  genuinely required.
- Do not add `unsafe` blocks.
- Run `cargo fmt` and `cargo clippy --workspace --all-targets` before opening a
  pull request.

## Workflow

1. Fork the repository and create a feature branch.
2. Implement the change with tests.
3. Run `cargo test --workspace` and `cargo clippy --workspace --all-targets`.
4. Open a pull request describing the change and its tests.

## Code style

- Use `rustfmt` defaults.
- Prefer `Mat` methods over direct buffer access when the intent is clearer.
- Return `CvResult<T>` when input validation can fail; return `Mat<T>` for pure
  transforms.
- Follow OpenCV naming and semantics for public functions so that porting code
  stays easy.
