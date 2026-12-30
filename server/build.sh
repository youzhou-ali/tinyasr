#!/bin/sh
# Prepare the three Docker build inputs on a Rust host with the Linux musl target.
set -eu
cd "$(dirname "$0")"
target=x86_64-unknown-linux-musl
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER="${CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER:-rust-lld}"
cargo build --release --locked --target "$target"
mkdir -p bundle
cp "$CARGO_TARGET_DIR/$target/release/tinyasr-server" bundle/
for model in zh.tzf silero_vad.onnx; do
    gzip -dc "../models/$model.gz" > "bundle/$model"
done
