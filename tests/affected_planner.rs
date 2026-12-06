//! The `make affected` planner: every mapping from changed paths to legs,
//! driven through the script's own `--print`, so the plan a contributor
//! reads is the plan these pins hold. The planner is allowed to run more
//! than a change needs and never less, so the pins check both directions —
//! the light sets are exact, and any path outside them is the full gate.
#![allow(
    clippy::pedantic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing
)]

use std::io::Write as _;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Run the planner over `paths` with `--print`, returning its output.
fn plan_output(paths: &[&str]) -> Output {
    let mut child = Command::new("bash")
        .arg(root().join("scripts").join("affected.sh"))
        .args(["--print", "--stdin"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("bash runs the planner");
    child
        .stdin
        .take()
        .expect("the planner takes stdin")
        .write_all(paths.join("\n").as_bytes())
        .expect("the paths reach the planner");
    child.wait_with_output().expect("the planner exits")
}

/// The legs the planner selects for `paths`, one per line.
fn plan(paths: &[&str]) -> Vec<String> {
    let out = plan_output(paths);
    assert!(
        out.status.success(),
        "the planner failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|line| !line.is_empty())
        .map(str::to_string)
        .collect()
}

/// What `make -n` prints for a target under an environment.
fn make_dry_run(target: &str, base: Option<&str>) -> String {
    let mut command = Command::new("make");
    command
        .args(["--no-print-directory", "-n"])
        .arg(target)
        .current_dir(root());
    if let Some(base) = base {
        command.env("BASE", base);
    }
    let out = command.output().expect("make runs");
    assert!(
        out.status.success(),
        "make -n {target} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// Whether a file exists at `relative` from the crate root.
fn exists(relative: &str) -> bool {
    root().join(relative).exists()
}

#[test]
fn a_docs_only_diff_selects_exactly_the_light_legs() {
    let legs = plan(&["README.md", "AGENTS.md", "CHANGELOG.md", "docs/notes.md"]);
    assert_eq!(
        legs,
        vec!["package-check", "docs"],
        "a docs diff pays for the tarball check and rustdoc, nothing more"
    );
    assert!(legs.len() <= 2, "a docs-only plan is at most two legs");
}

#[test]
fn a_manifest_or_makefile_diff_selects_the_full_gate() {
    for path in ["Cargo.toml", "Makefile"] {
        assert_eq!(
            plan(&[path]),
            vec!["ci"],
            "{path}: a feature, a dependency, or a leg definition can reach every leg"
        );
    }
}

#[test]
fn a_provider_diff_selects_the_conformance_leg() {
    let legs = plan(&["src/provider/openai.rs"]);
    assert!(
        legs.contains(&"conformance".to_string()),
        "a provider change runs the cassette conformance leg: {legs:?}"
    );
    assert!(legs.contains(&"check-features".to_string()), "{legs:?}");
    assert!(legs.contains(&"providers".to_string()), "{legs:?}");
    assert!(!legs.contains(&"ci".to_string()), "{legs:?}");
}

#[test]
fn a_provider_test_diff_selects_the_provider_legs() {
    for path in [
        "tests/provider_wires.rs",
        "tests/provider_conformance.rs",
        "tests/provider_error_path.rs",
        "tests/wire_tap.rs",
    ] {
        let legs = plan(&[path]);
        assert!(
            legs.contains(&"conformance".to_string()),
            "{path}: {legs:?}"
        );
        assert!(
            legs.contains(&"provider-tests".to_string()),
            "{path}: the changed integration test runs, not just compiles: {legs:?}"
        );
        assert!(!legs.contains(&"ci".to_string()), "{path}: {legs:?}");
    }
}

#[test]
fn a_derive_diff_selects_the_derive_legs() {
    assert_eq!(
        plan(&["crates/derive/src/lib.rs"]),
        vec!["derive-check", "derive-consumer"],
        "the derive crate on its own, plus its external consumer"
    );
}

#[test]
fn a_golden_diff_selects_the_leg_that_reads_it() {
    assert_eq!(
        plan(&["tests/golden/openai_wire.json"]),
        vec!["golden"],
        "a request JSON change reruns golden_requests"
    );
    assert_eq!(
        plan(&["tests/golden/fs/edit_found.golden"]),
        vec!["fs-golden"],
        "an fs fixture change reruns fs_golden, the binary that reads it"
    );
}

#[test]
fn anything_else_selects_the_full_gate() {
    for path in [
        "src/engine/bare.rs",
        "src/observer.rs",
        "tests/source_hygiene.rs",
        "scripts/affected.sh",
        ".github/workflows/ci.yml",
    ] {
        assert_eq!(plan(&[path]), vec!["ci"], "{path}");
    }
}

#[test]
fn a_mixed_diff_takes_the_union_in_ci_order() {
    assert_eq!(
        plan(&["src/provider/openai.rs", "tests/golden/x.json", "README.md"]),
        vec![
            "package-check",
            "check-features",
            "providers",
            "conformance",
            "provider-tests",
            "golden",
            "docs"
        ],
        "every leg the union names, once, in the order make ci runs them"
    );
}

#[test]
fn one_full_gate_path_makes_the_whole_plan_the_full_gate() {
    assert_eq!(
        plan(&["README.md", "src/engine/bare.rs"]),
        vec!["ci"],
        "a plan that quietly skipped a leg would be worse than no plan"
    );
}

#[test]
fn a_full_gate_plan_names_the_paths_that_forced_it() {
    let out = plan_output(&["src/provider/openai.rs", "README.md", "src/engine/bare.rs"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .collect::<Vec<_>>(),
        vec!["ci"],
        "stdout stays the bare plan — the explanation belongs to stderr"
    );
    assert!(
        stderr.contains("src/engine/bare.rs"),
        "the one path with no narrower leg is named: {stderr}"
    );
    assert!(
        !stderr.contains("openai.rs") && !stderr.contains("README.md"),
        "paths with a narrower leg are not blamed for the full gate: {stderr}"
    );
}

#[test]
fn the_full_gate_explanation_lists_five_paths_then_counts_the_rest() {
    let forcing: Vec<String> = (0..7).map(|i| format!("src/forcing_{i}.rs")).collect();
    let paths: Vec<&str> = forcing.iter().map(String::as_str).collect();
    let out = plan_output(&paths);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "a long explanation must not abort the planner: {stderr}"
    );
    assert!(
        stderr.contains("src/forcing_4.rs") && !stderr.contains("src/forcing_5.rs"),
        "five paths are named and the rest are counted: {stderr}"
    );
    assert!(stderr.contains("… and 2 more"), "{stderr}");
}

#[test]
fn an_empty_diff_plans_nothing() {
    assert!(plan(&[]).is_empty());
    assert!(plan(&["", ""]).is_empty(), "blank lines are not paths");
}

#[test]
fn every_planned_leg_is_a_target_make_knows() {
    let legs = plan(&[
        "src/provider/openai.rs",
        "crates/derive/src/lib.rs",
        "tests/golden/x.json",
        "tests/golden/fs/x.golden",
        "README.md",
    ]);
    assert!(
        legs.len() >= 7,
        "the union covers the planner's own legs: {legs:?}"
    );
    for leg in legs {
        let dry = make_dry_run(&leg, None);
        assert!(!dry.trim().is_empty(), "make knows the planned leg {leg}");
    }
}

#[test]
fn the_make_target_hands_the_base_to_the_planner() {
    let dry = make_dry_run("affected", None);
    assert!(
        dry.contains("scripts/affected.sh --base ${BASE:-origin/master}"),
        "the target defaults the base to origin/master: {dry}"
    );
}

#[test]
fn base_names_the_ref_the_planner_diffs_from() {
    // The shell expands BASE, so make -n cannot show it; run the plan for
    // real against HEAD, whose diff from itself is empty. An ignored BASE
    // would diff origin/master instead and plan that branch's changes.
    let out = Command::new("make")
        .args(["--no-print-directory", "affected-plan"])
        .env("BASE", "HEAD")
        .current_dir(root())
        .output()
        .expect("make runs");
    assert!(
        out.status.success(),
        "make affected-plan failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        String::from_utf8_lossy(&out.stdout).trim().is_empty(),
        "BASE=HEAD plans nothing: {}",
        String::from_utf8_lossy(&out.stdout)
    );
}

#[test]
fn an_unknown_base_ref_is_refused_with_a_hint() {
    let out = Command::new("bash")
        .arg(root().join("scripts").join("affected.sh"))
        .args(["--print", "--base", "no-such-ref-anywhere"])
        .current_dir(root())
        .output()
        .expect("the planner runs");
    assert_eq!(out.status.code(), Some(2), "a usage failure, not a plan");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("fetch") && stderr.contains("BASE="),
        "the refusal says how to proceed: {stderr}"
    );
}

#[test]
fn the_pull_request_template_carries_the_changelog_and_migration_sections() {
    let template = std::fs::read_to_string(root().join(".github/PULL_REQUEST_TEMPLATE.md"))
        .expect("the template reads");
    let sections = ["## Changelog", "## Migration"]
        .iter()
        .filter(|heading| template.lines().any(|line| line == **heading))
        .count();
    assert_eq!(sections, 2, "both headings stand on their own line");
    assert!(
        template.contains("Added|Changed|Fixed|Removed|Security"),
        "the changelog line names every Keep a Changelog category the changelog uses"
    );
    assert!(
        exists("scripts/affected.sh") && exists("scripts/check-dependency-floors.py"),
        "the planner sits beside the repo's other script"
    );
}
