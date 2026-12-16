#!/bin/sh
set -e
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/lock-free-target}"
rustup toolchain install nightly --component rust-src
RUSTFLAGS="-Zsanitizer=thread" cargo +nightly test -Zbuild-std --target x86_64-unknown-linux-gnu --tests -- --nocapture
