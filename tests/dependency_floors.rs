//! The dependency-floors script's manifest reader. The root manifest ships a
//! per-target table — `[target.'cfg(unix)'.dependencies]` — and the script
//! once refused any `[target…]` outright, so `make floors` exited before
//! checking a single floor. These pins drive the script's own functions
//! through `python3`: every workspace manifest reads, a per-target
//! requirement lowers to its floor like any other, and a table under a
//! target that is not a dependency table is still refused. The pins skip
//! where `python3` 3.11 or newer is not on PATH — `make floors`, their
//! subject, needs it anyway.
#![allow(
    clippy::pedantic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing
)]

use std::path::PathBuf;
use std::process::{Command, Output};

/// Load the script as a module; every snippet starts with these lines.
const LOAD: &str = concat!(
    "import importlib.util, json, pathlib, tempfile\n",
    "spec = importlib.util.spec_from_file_location('floors', ",
    "'scripts/check-dependency-floors.py')\n",
    "floors = importlib.util.module_from_spec(spec)\n",
    "spec.loader.exec_module(floors)\n",
);

const READ_EVERY_MANIFEST: &str = concat!(
    "found = {}\n",
    "for package in floors.workspace_packages():\n",
    "    label = '.' if package == floors.ROOT else ",
    "package.relative_to(floors.ROOT).as_posix()\n",
    "    requirements = floors.direct_requirements(package / 'Cargo.toml', label)\n",
    "    for (table, name), requirement in requirements.items():\n",
    "        found[f'{label} {table} {name}'] = requirement\n",
    "print(json.dumps(found))\n",
);

const REWRITE_A_SYNTHETIC_MANIFEST: &str = concat!(
    "manifest = pathlib.Path(tempfile.mkdtemp()) / 'Cargo.toml'\n",
    "nl, bs = chr(10), chr(92)\n",
    "header = '[target.\"cfg(all(unix, target_arch = ' + bs + '\"x86_64' + bs + '\"))\".dependencies]'\n",
    "manifest.write_text(nl.join([\n",
    "    \"[target.'cfg(unix)'.dependencies]\",\n",
    "    'libc = { version = \"0.2.183\", optional = true }',\n",
    "    '',\n",
    "    '[dependencies]',\n",
    "    'tokio = { version = \"1.52.3\", features = [\"rt\"] }',\n",
    "    '',\n",
    "    '[target.\"cfg(windows)\".dependencies]',\n",
    "    'winapi = \"0.3\"',\n",
    "    '',\n",
    "    header,\n",
    "    'num_cpus = \"1\"',\n",
    "    '',\n",
    "]))\n",
    "requirements = floors.direct_requirements(manifest, 't')\n",
    "report = floors.rewrite(manifest, requirements, 't')\n",
    "print(json.dumps({'text': manifest.read_text(), 'report': report}))\n",
);

const STAGED_PACKAGES: &str = concat!(
    "print(json.dumps([\n",
    "    '.' if package == floors.ROOT else package.relative_to(floors.ROOT).as_posix()\n",
    "    for package in floors.staged_packages()\n",
    "]))\n",
);

const REFUSE_A_NON_DEPENDENCY_TABLE: &str = concat!(
    "import sys\n",
    "manifest = pathlib.Path(tempfile.mkdtemp()) / 'Cargo.toml'\n",
    "manifest.write_text('[target.\"cfg(unix)\".rustflags]\\nfoo = \"1\"\\n')\n",
    "try:\n",
    "    floors.direct_requirements(manifest, 'x')\n",
    "except floors.FloorError as error:\n",
    "    print(error)\n",
    "    sys.exit(3)\n",
    "sys.exit(0)\n",
);

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Skip the calling test when `python3` on PATH cannot `import tomllib`
/// (Python 3.11 or newer): the floors script parses manifests with it and
/// `make floors` already requires it, so a machine that only wants
/// `cargo test` should not fail for its absence.
fn skip_without_python() -> bool {
    let available = Command::new("python3")
        .args(["-c", "import tomllib"])
        .output()
        .is_ok_and(|out| out.status.success());
    if !available {
        eprintln!("skipping: python3 with tomllib (3.11+) is not on PATH; make floors needs it");
    }
    !available
}

/// Run a snippet body, after [`LOAD`], from the repository root.
fn run_floors(body: &str) -> Output {
    Command::new("python3")
        .args(["-c", &format!("{LOAD}{body}")])
        .current_dir(root())
        .output()
        .expect("python3 runs the floors script — make floors needs it")
}

/// Run a snippet that ends in one `print(json.dumps(...))`, parsed.
fn floors_json(body: &str) -> serde_json::Value {
    let out = run_floors(body);
    assert!(
        out.status.success(),
        "the floors script failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("the snippet prints one JSON value")
}

#[test]
fn every_workspace_manifest_reads_including_per_target_tables() {
    if skip_without_python() {
        return;
    }
    let found = floors_json(READ_EVERY_MANIFEST);
    let found = found.as_object().expect("a map of requirements");
    assert!(
        !found.is_empty(),
        "the workspace declares registry-resolved dependencies"
    );
    assert!(
        found
            .keys()
            .any(|key| key == ". target.cfg(unix).dependencies libc"),
        "the root manifest's per-target libc requirement is read, keyed by its canonical header: {found:?}"
    );
}

#[test]
fn a_path_dependency_outside_the_workspace_is_staged_for_resolution() {
    if skip_without_python() {
        return;
    }
    let staged = floors_json(STAGED_PACKAGES);
    let staged: Vec<&str> = staged
        .as_array()
        .expect("a list of package directories")
        .iter()
        .filter_map(serde_json::Value::as_str)
        .collect();
    assert!(
        staged.contains(&"crates/sqlite") && staged.contains(&"."),
        "the workspace packages are still staged: {staged:?}"
    );
    assert!(
        staged.contains(&"crates/vector"),
        "`crates/vector` is excluded from the workspace, but `crates/sqlite` dev-depends on it by path, and cargo resolves the whole graph before a floor is checked: a copy without it fails resolution instead of a floor: {staged:?}"
    );
}

#[test]
fn a_per_target_requirement_lowers_to_its_floor_like_any_other() {
    if skip_without_python() {
        return;
    }
    let result = floors_json(REWRITE_A_SYNTHETIC_MANIFEST);
    let text = result["text"].as_str().expect("the rewritten manifest");
    let lines: Vec<&str> = result["report"]
        .as_array()
        .expect("the report lines")
        .iter()
        .filter_map(serde_json::Value::as_str)
        .collect();
    assert!(
        text.contains("libc = { version = \"=0.2.183\", optional = true }"),
        "a single-quoted target header's inline requirement is lowered: {text}"
    );
    assert!(
        text.contains("winapi = \"=0.3.0\""),
        "a double-quoted target header's bare requirement is lowered: {text}"
    );
    assert!(
        text.contains("num_cpus = \"=1.0.0\""),
        "a target written with escaped quotes is decoded and lowered: {text}"
    );
    assert!(
        text.contains("tokio = { version = \"=1.52.3\""),
        "the plain tables keep lowering: {text}"
    );
    assert!(
        lines.contains(&"t: libc 0.2.183 -> =0.2.183")
            && lines.contains(&"t: winapi 0.3 -> =0.3.0")
            && lines.contains(&"t: num_cpus 1 -> =1.0.0"),
        "every rewrite is reported before the check runs: {lines:?}"
    );
}

#[test]
fn a_table_under_a_target_that_is_not_a_dependency_table_is_refused() {
    if skip_without_python() {
        return;
    }
    let out = run_floors(REFUSE_A_NON_DEPENDENCY_TABLE);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(
        out.status.code(),
        Some(3),
        "a shape the script cannot read is refused, not skipped: {stdout}"
    );
    assert!(
        stdout.contains("not a dependency table"),
        "the refusal names the shape: {stdout}"
    );
}
