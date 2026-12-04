.PHONY: all release test clean

all: release

release:
	RUSTFLAGS="-C target-cpu=native" cargo build --release
	cp target/release/rewinding ./rewinding

test:
	cargo test

clean:
	cargo clean
	rm -f ./rewinding
