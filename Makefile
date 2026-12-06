.PHONY: train eval test lint fmt run clean

train:
	cargo run --release -p mmx-cli -- train --iters 200 --out target/ppo.json

eval:
	cargo run --release -p mmx-cli -- eval --seeds 5

test:
	cargo test

lint:
	cargo clippy --all-targets -- -D warnings
	cargo fmt --check

fmt:
	cargo fmt

run:
	@echo "Dockerfile was cut from this submission; build the release binary instead."
	cargo run --release -p mmx-cli -- eval --no-rl --seeds 3

clean:
	cargo clean
