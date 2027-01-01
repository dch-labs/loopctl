.PHONY: check test clippy fmt docs ci lint examples e2e e2e-providers e2e-ollama conformance check-default check-no-default check-features package-check affected affected-plan golden fs-golden derive-check providers provider-tests floors redaction-minimal search_tools-minimal digest-canonical derive-consumer darwin-clippy windows-check vector-check vector-e2e client-check doc-census

ci: fmt package-check check check-default check-no-default check-features clippy test docs examples redaction-minimal search_tools-minimal digest-canonical derive-consumer darwin-clippy windows-check vector-check client-check

affected:
	@bash scripts/affected.sh --base $${BASE:-origin/master}

affected-plan:
	@bash scripts/affected.sh --base $${BASE:-origin/master} --print

golden:
	cargo test --all-features --test golden_requests

fs-golden:
	cargo test --all-features --test fs_golden

derive-check:
	cargo clippy --all-targets -p loopctl-derive -- -D warnings
	cargo test -p loopctl-derive

providers:
	cargo test --all-features --lib provider::

provider-tests:
	cargo test --all-features --test provider_error_path --test provider_forensics --test provider_probes --test provider_survival --test provider_wires --test wire_tap

check:
	cargo check --all-features

check-default:
	cargo clippy --all-targets -- -D warnings

check-no-default:
	cargo clippy --all-targets --no-default-features -- -D warnings

check-features:
	cargo check --features openai --tests
	cargo check --features anthropic --tests
	cargo check --features gemini --tests
	cargo check --features bedrock --tests
	cargo check --features ollama --tests
	cargo check --features vector_index --tests
	cargo check --features openai,vector_index --tests
	cargo check --features ollama,vector_index --tests
	cargo check --features wire-tap,openai,vector_index --tests
	cargo check --features wire-tap --tests
	cargo check --no-default-features --features cassette --tests
	cargo check --features cassette,openai,testing --tests
	cargo check --no-default-features --features pdf --tests
	cargo check --features providers --tests

test:
	cargo test
	cargo test --all-features
	cargo test --features testing --lib
	cargo test --doc --all-features
	cargo test -p loopctl-derive
	cargo test -p loopctl-sqlite
	cargo test -p loopctl-sqlite --features sqlite-vec
	cargo test -p loopctl-hnsw
	cargo test -p loopctl-otel
	cargo test -p loopctl-otel --features logs
	cargo test -p loopctl-langfuse

clippy:
	cargo clippy --all-targets --all-features -- -D warnings
	cargo clippy --all-targets -p loopctl-derive -- -D warnings
	cargo clippy --all-targets -p loopctl-sqlite -- -D warnings
	cargo clippy --all-targets -p loopctl-sqlite --features sqlite-vec -- -D warnings
	cargo clippy --all-targets -p loopctl-hnsw -- -D warnings
	cargo clippy --all-targets -p loopctl-otel -- -D warnings
	cargo clippy --all-targets -p loopctl-otel --features logs -- -D warnings
	cargo clippy --all-targets -p loopctl-langfuse -- -D warnings

darwin-clippy:
	cargo clippy --target aarch64-apple-darwin --features fs_tools -- -D warnings

windows-check:
	cargo check --target x86_64-pc-windows-msvc --features shell_tools,fs_tools,search_tools
	cargo check --target x86_64-pc-windows-msvc -p loopctl-client

fmt:
	cargo fmt --all -- --check

doc-census:
	@out=$$(cargo test --test doctest_census 2>&1); status=$$?; \
	totals=$$(cargo test --test doctest_census -- --nocapture the_census_reports_live_totals 2>&1 | grep '^doc blocks:'); \
	printf '%s\n' "$${totals:-doc blocks: n/a — the census failed}"; \
	if [ $$status -ne 0 ]; then printf '%s\n' "$$out"; else printf '%s\n' "$$out" | tail -1; fi; \
	exit $$status

lint:
	cargo fmt --all

floors:
	python3 scripts/check-dependency-floors.py

docs:
	RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features
	RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p loopctl-sqlite
	RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p loopctl-sqlite --features sqlite-vec
	RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p loopctl-hnsw
	RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p loopctl-otel
	RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p loopctl-otel --features logs
	RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p loopctl-langfuse

examples:
	cargo build --examples --all-features
	cargo build -p loopctl-sqlite --examples
	cargo build -p loopctl-sqlite --features sqlite-vec --examples
	cargo build -p loopctl-otel --examples
	cargo build -p loopctl-langfuse --examples

define PROBE_TEXT
fn main() {
    let patterns = loopctl::middleware::redaction::SecretPatternSet::default_common();
    let token = "abcdef12345678901234";
    assert!(token.len() >= 8, "the probe token must be at least 8 bytes for the window scan");
    let mut text = format!("Authorization: Bearer {token}");
    let count = patterns.scrub(&mut text);
    assert!(count > 0, "the curated bearer pattern must compile and redact");
    assert!(text.contains("[REDACTED:"), "the bearer header must be scrubbed, got: {text}");
    // The window scan slices bytes, so keep the probe token ASCII.
    for i in 0..=token.len() - 8 {
        assert!(!text.contains(&token[i..i + 8]), "token material survived at offset {i}: {} in {text}", &token[i..i + 8]);
    }
    let aws_key = "AKIAIOSFODNN7EXAMPLE";
    let mut aws_text = format!("aws_access_key_id = {aws_key}");
    assert!(patterns.scrub(&mut aws_text) > 0, "the curated AWS access-key pattern must compile and redact");
    assert!(!aws_text.contains(aws_key), "the AWS access key survived: {aws_text}");
    let entropy_token = "wJalrXUtnFEMIK7MDENGbPxRfiCYEXAMPLEKEY";
    let mut plain = entropy_token.to_string();
    assert!(patterns.scrub(&mut plain) > 0, "the entropy heuristic must redact a high-entropy token");
    assert!(!plain.contains(entropy_token), "the high-entropy token survived: {plain}");
}
endef

define DIGEST_PROBE_TEXT
fn main() {
    let first = loopctl::tool::permission::GateDecision::args_digest(&serde_json::json!({
        "path": "/tmp/x",
        "limit": 10
    }));
    let second = loopctl::tool::permission::GateDecision::args_digest(&serde_json::json!({
        "limit": 10,
        "path": "/tmp/x"
    }));
    assert_eq!(
        first, "f1ed61cd8ca5e26b",
        "the gate digest must stay canonical under a preserve_order serde_json backend, got {first}"
    );
    assert_eq!(
        first, second,
        "key order must not move the gate digest under a preserve_order backend"
    );
}
endef

redaction-minimal: export PROBE_MAIN = $(PROBE_TEXT)
redaction-minimal:
	@tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT INT TERM; \
	edition=$$(sed -n 's/^edition = "\([^"]*\)".*/\1/p' Cargo.toml); \
	rust_version=$$(sed -n 's/^rust-version = "\([^"]*\)".*/\1/p' Cargo.toml); \
	[ -n "$$edition" ] && [ -n "$$rust_version" ] || { echo "redaction-minimal: cannot derive edition/rust-version from Cargo.toml" >&2; exit 1; }; \
	mkdir -p "$$tmp/src"; \
	printf '[package]\nname = "redaction-minimal-probe"\nversion = "0.0.0"\nedition = "%s"\nrust-version = "%s"\npublish = false\n\n[dependencies]\nloopctl = { path = "%s", features = ["redaction"] }\n\n[workspace]\n' "$$edition" "$$rust_version" "$(CURDIR)" > "$$tmp/Cargo.toml"; \
	printf '%s' "$$PROBE_MAIN" > "$$tmp/src/main.rs"; \
	CARGO_TARGET_DIR="$(CURDIR)/target/redaction-minimal" cargo run --quiet --manifest-path "$$tmp/Cargo.toml"

define SEARCH_PROBE_TEXT
fn main() {
    let folded = loopctl::tool::builtin::search::content::compile_pattern("\u{0439}", true)
        .expect("the pattern must compile under search_tools alone");
    assert!(folded.is_match("\u{0419}"), "case-insensitive matching must fold non-ASCII letters under search_tools alone");
    let words = loopctl::tool::builtin::search::content::compile_pattern(r"\w+", false)
        .expect("the class pattern must compile under search_tools alone");
    assert!(words.is_match("\u{0441}\u{043b}\u{043e}\u{0432}\u{043e}"), "Perl classes must stay Unicode-aware, not ASCII-only, under search_tools alone");
}
endef

search_tools-minimal: export SEARCH_PROBE_MAIN = $(SEARCH_PROBE_TEXT)
search_tools-minimal:
	@tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT INT TERM; \
	edition=$$(sed -n 's/^edition = "\([^"]*\)".*/\1/p' Cargo.toml); \
	rust_version=$$(sed -n 's/^rust-version = "\([^"]*\)".*/\1/p' Cargo.toml); \
	[ -n "$$edition" ] && [ -n "$$rust_version" ] || { echo "search_tools-minimal: cannot derive edition/rust-version from Cargo.toml" >&2; exit 1; }; \
	mkdir -p "$$tmp/src"; \
	printf '[package]\nname = "search-tools-minimal-probe"\nversion = "0.0.0"\nedition = "%s"\nrust-version = "%s"\npublish = false\n\n[dependencies]\nloopctl = { path = "%s", features = ["search_tools"] }\n\n[workspace]\n' "$$edition" "$$rust_version" "$(CURDIR)" > "$$tmp/Cargo.toml"; \
	printf '%s' "$$SEARCH_PROBE_MAIN" > "$$tmp/src/main.rs"; \
	CARGO_TARGET_DIR="$(CURDIR)/target/search-tools-minimal" cargo run --quiet --manifest-path "$$tmp/Cargo.toml"

digest-canonical: export DIGEST_PROBE_MAIN = $(DIGEST_PROBE_TEXT)
digest-canonical:
	@tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT INT TERM; \
	edition=$$(sed -n 's/^edition = "\([^"]*\)".*/\1/p' Cargo.toml); \
	rust_version=$$(sed -n 's/^rust-version = "\([^"]*\)".*/\1/p' Cargo.toml); \
	[ -n "$$edition" ] && [ -n "$$rust_version" ] || { echo "digest-canonical: cannot derive edition/rust-version from Cargo.toml" >&2; exit 1; }; \
	mkdir -p "$$tmp/src"; \
	printf '[package]\nname = "digest-canonical-probe"\nversion = "0.0.0"\nedition = "%s"\nrust-version = "%s"\npublish = false\n\n[dependencies]\nloopctl = { path = "%s" }\nserde_json = { version = "1", features = ["preserve_order"] }\n\n[workspace]\n' "$$edition" "$$rust_version" "$(CURDIR)" > "$$tmp/Cargo.toml"; \
	printf '%s' "$$DIGEST_PROBE_MAIN" > "$$tmp/src/main.rs"; \
	CARGO_TARGET_DIR="$(CURDIR)/target/digest-canonical" cargo run --quiet --manifest-path "$$tmp/Cargo.toml"

e2e: e2e-providers e2e-ollama

conformance:
	cargo test --features cassette,openai,anthropic,gemini --test provider_conformance -- --test-threads=1

e2e-providers:
	LOOPCTL_E2E=1 cargo test --features cassette,ollama,openai,anthropic,gemini,grok,deepseek,zai --test provider_e2e -- --nocapture --test-threads=1

e2e-ollama:
	@test -n "$(OLLAMA_MODEL)" || { echo "ERROR: set OLLAMA_MODEL (e.g. make e2e-ollama OLLAMA_MODEL=qwen2.5:7b)"; exit 1; }
	LOOPCTL_E2E=1 cargo test --features ollama,grammar --test constrained_decode -- --nocapture
	LOOPCTL_E2E=1 cargo test --features ollama --test examples_e2e -- --nocapture
	LOOPCTL_E2E=1 cargo test --features ollama --test provider_survival -- --nocapture
	LOOPCTL_E2E=1 cargo test --features ollama --test structured_output -- --nocapture

derive-consumer:
	RUSTFLAGS="-D warnings" cargo build --manifest-path crates/derive/tests/consumer/Cargo.toml --quiet

vector-check:
	cargo fmt --all --check --manifest-path crates/vector/Cargo.toml
	cargo clippy --manifest-path crates/vector/Cargo.toml --all-targets -- -D warnings
	cargo clippy --manifest-path crates/vector/Cargo.toml --no-default-features --features testing --all-targets -- -D warnings
	cargo clippy --manifest-path crates/vector/Cargo.toml --no-default-features --features qdrant --all-targets -- -D warnings
	cargo clippy --manifest-path crates/vector/Cargo.toml --no-default-features --features pgvector --all-targets -- -D warnings
	cargo clippy --manifest-path crates/vector/Cargo.toml --all-targets --all-features -- -D warnings
	cargo check --manifest-path crates/vector/Cargo.toml --all-features
	RUSTDOCFLAGS="-D warnings" cargo doc --manifest-path crates/vector/Cargo.toml --no-deps --all-features
	RUSTDOCFLAGS="-D warnings" cargo doc --manifest-path crates/vector/Cargo.toml --no-deps --no-default-features
	cargo test --manifest-path crates/vector/Cargo.toml --lib --all-features
	cargo test --manifest-path crates/vector/Cargo.toml --doc --all-features

vector-e2e:
	LOOPCTL_VECTOR_E2E=1 cargo test --manifest-path crates/vector/Cargo.toml --features qdrant,pgvector,testing --test qdrant --test pgvector

client-check:
	cargo fmt -p loopctl-client -- --check
	cargo clippy -p loopctl-client --all-targets -- -D warnings
	cargo clippy -p loopctl-client --all-targets --features tls -- -D warnings
	cargo check -p loopctl-client
	cargo check -p loopctl-client --features tls
	RUSTDOCFLAGS="-D warnings" cargo doc -p loopctl-client --no-deps
	RUSTDOCFLAGS="-D warnings" cargo doc -p loopctl-client --no-deps --features tls
	cargo test -p loopctl-client
	cargo test -p loopctl-client --features tls

package-check:
	@listing=$$(cargo package --list --allow-dirty --no-verify 2>/dev/null) || { \
		printf 'package-check: cargo package --list failed, so the tarball was never listed\n' >&2; \
		exit 1; \
	}; \
	stray=$$(printf '%s\n' "$$listing" | grep -Ei '^[^/]+\.(md|markdown)$$' | grep -vEx 'CHANGELOG.md|README.md|TESTING.md' || true); \
	if [ -n "$$stray" ]; then \
		printf 'package-check: the tarball carries crate-root documents that are not part of the crate:\n' >&2; \
		printf '%s\n' "$$stray" | sed 's/^/  /' >&2; \
		printf 'Move them out of the crate root, or out of the Cargo.toml `include` allowlist.\n' >&2; \
		exit 1; \
	fi; \
	missing=""; \
	for doc in CHANGELOG.md README.md TESTING.md; do \
		printf '%s\n' "$$listing" | grep -qxF "$$doc" || missing="$$missing $$doc"; \
	done; \
	if [ -n "$$missing" ]; then \
		printf 'package-check: the tarball is missing crate-root documents it ships with:%s\n' "$$missing" >&2; \
		exit 1; \
	fi; \
	[ -n "$$listing" ] || { printf 'package-check: the tarball listing is empty\n' >&2; exit 1; }; \
	dotted=$$(printf '%s\n' "$$listing" | grep -E '(^|/)\.' | grep -vxF '.cargo_vcs_info.json' || true); \
	if [ -n "$$dotted" ]; then \
		printf 'package-check: dot-prefixed entries ship in the tarball:\n' >&2; \
		printf '%s\n' "$$dotted" | sed 's/^/  /' >&2; \
		printf 'Nothing in the allowlist may name a dotfile or a dot-directory.\n' >&2; \
		exit 1; \
	fi; \
	allow=$$(sed -n '/^include = \[$$/,/^\]$$/p' Cargo.toml | sed -n 's/^[[:space:]]*"\(.*\)",*$$/\1/p'); \
	[ -n "$$allow" ] || { printf 'package-check: Cargo.toml [package] declares no include allowlist\n' >&2; exit 1; }; \
	outside=$$(printf '%s\n' "$$listing" | while IFS= read -r entry; do \
		case "$$entry" in Cargo.toml|Cargo.toml.orig|Cargo.lock|.cargo_vcs_info.json) continue;; esac; \
		ok=0; \
		for pattern in $$allow; do \
			case "$$pattern" in \
				/*/**) dir=$${pattern#/}; dir=$${dir%%/"**"}/; case "$$entry" in "$$dir"*) ok=1;; esac;; \
				/*) [ "$$entry" = "$${pattern#/}" ] && ok=1;; \
			esac; \
		done; \
		[ $$ok -eq 1 ] || printf '%s\n' "$$entry"; \
	done); \
	if [ -n "$$outside" ]; then \
		printf 'package-check: the tarball carries entries outside the Cargo.toml `include` allowlist:\n' >&2; \
		printf '%s\n' "$$outside" | sed 's/^/  /' >&2; \
		printf 'Ship it on purpose (name it in `include`) or keep it out of the package.\n' >&2; \
		exit 1; \
	fi; \
	printf 'package-check: the tarball is exactly the include allowlist (%s entries; root documents are exactly CHANGELOG.md, README.md, TESTING.md)\n' "$$(printf '%s\n' "$$listing" | wc -l)"
