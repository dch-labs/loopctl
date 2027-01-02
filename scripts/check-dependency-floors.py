#!/usr/bin/env python3
"""Prove the dependency floors build instead of asserting them.

Every direct dependency requirement in the workspace manifests is rewritten to
the minimum version it admits — ``^1.2.3`` becomes ``=1.2.3``, ``^1`` becomes
``=1.0.0`` — in a temporary copy of the workspace, and the copy is checked
against a fresh lockfile with ``cargo check --workspace --all-features``. A
floor that no longer compiles fails here, nightly, instead of downstream for
a user whose resolve landed on it. Raising a floor is a manifest change with
a changelog entry; this script only proves what the manifest already claims.
Dependencies under a per-target table — ``[target.'cfg(unix)'.dependencies]``
or a triple — are read and rewritten like any other direct dependency. A
package the workspace names by path but excludes from itself (``crates/vector``)
is copied so the copy resolves, and keeps the floors it ships: the check builds
workspace members only, so lowering it would narrow the resolve the members are
checked against without proving anything about them.

Usage::

    scripts/check-dependency-floors.py [--keep] [--all-targets]

        --keep         leave the rewritten copy in place for inspection
        --all-targets  also check tests, examples, and benches, so the
                       dev-dependency floors compile instead of only resolving

The exit status is cargo's. Every rewrite is reported before the check runs.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEPENDENCY_TABLES = ("dependencies", "dev-dependencies", "build-dependencies")
PACKAGE_DIRECTORIES = ("src", "examples", "tests", "benches")
PACKAGE_FILES = ("build.rs", "rust-toolchain", "rust-toolchain.toml")
IGNORED = shutil.ignore_patterns("target")
TARGET_DIR = ROOT / "target" / "floors"
SECTION_HEADER = re.compile(r"^\s*\[([^\]]+)\]\s*$")
BARE_REQUIREMENT = re.compile(r'^(\s*)([A-Za-z0-9_-]+)\s*=\s*"([^"]+)"(.*)$', re.DOTALL)
TABLE_OPENING = re.compile(r"^\s*([A-Za-z0-9_-]+)\s*=\s*\{")
INLINE_VERSION = re.compile(r'(\bversion\s*=\s*)"([^"]+)"')


class FloorError(Exception):
    """A requirement or manifest shape this script refuses to guess at."""


def version_key(text: str, requirement: str) -> tuple[int, int, int, int, str]:
    """Order ``X.Y.Z`` so any pre-release sits below the release it precedes."""
    core, _, pre = text.partition("-")
    parts = core.split(".")
    if len(parts) > 3 or not all(part.isdigit() for part in parts):
        raise FloorError(f"{requirement!r}: {text!r} is not a plain semver")
    major, minor, patch = (int(part) for part in (*parts, "0", "0", "0")[:3])
    return (major, minor, patch, 0 if pre else 1, pre)


def floor_of(requirement: str) -> str:
    """Return ``=X.Y.Z``, the lowest version a cargo requirement admits."""
    lowest: tuple[int, int, int, int, str] | None = None
    for clause in requirement.split(","):
        clause = clause.strip()
        if not clause:
            continue
        match = re.fullmatch(r"(\^|=|~|>=|>|<=|<)?\s*(\S+)", clause)
        if match is None:
            raise FloorError(f"cannot read requirement {requirement!r}")
        operator, version = match.group(1) or "^", match.group(2)
        if operator in ("<", "<="):
            continue
        if operator == ">":
            raise FloorError(f"{requirement!r}: an exclusive lower bound has no minimum")
        if version == "*":
            raise FloorError(f"{requirement!r}: a wildcard requirement has no floor")
        version = version.removesuffix(".*").rstrip(".")
        candidate = version_key(version, requirement)
        if lowest is None or candidate > lowest:
            lowest = candidate
    if lowest is None:
        raise FloorError(f"{requirement!r}: no lower bound")
    major, minor, patch, _, pre = lowest
    return f"={major}.{minor}.{patch}" + (f"-{pre}" if pre else "")


def canonical_table(header: str) -> str:
    """Key a manifest table header the way ``direct_requirements`` reports it.

    A per-target header is decoded as TOML, so a target a manifest writes
    with quotes or escaped quotes meets the ``tomllib``-decoded key on one
    string; anything that does not decode to one target and one table is
    left as written.
    """
    if not header.startswith("target."):
        return header
    try:
        decoded = tomllib.loads(f"[{header}]")
    except tomllib.TOMLDecodeError:
        return header
    tables = decoded.get("target", {})
    if len(tables) != 1:
        return header
    target, sections = next(iter(tables.items()))
    if len(sections) != 1:
        return header
    return f"target.{target}.{next(iter(sections))}"


def direct_requirements(manifest: Path, label: str) -> dict[tuple[str, str], str]:
    """Map every registry-resolved direct dependency to its requirement.

    Keys are ``(canonical_table, name)``; a per-target dependency is keyed by
    its canonical header, ``target.cfg(unix).dependencies``, so ``rewrite``
    can find it from the manifest line alone.
    """
    parsed = tomllib.loads(manifest.read_text())
    if parsed.get("patch"):
        raise FloorError(f"{label}: a [patch] section is not supported")
    if parsed.get("workspace", {}).get("dependencies"):
        raise FloorError(f"{label}: [workspace.dependencies] is not supported")
    tables = {table: parsed.get(table, {}) for table in DEPENDENCY_TABLES}
    for target, sections in parsed.get("target", {}).items():
        for table, specs in sections.items():
            if table not in DEPENDENCY_TABLES:
                raise FloorError(
                    f"{label}: [target.{target}.{table}] is not a dependency table"
                )
            tables[f"target.{target}.{table}"] = specs
    requirements: dict[tuple[str, str], str] = {}
    for table, specs in tables.items():
        for name, spec in specs.items():
            if isinstance(spec, dict):
                if "path" not in spec and "version" in spec:
                    requirements[(table, name)] = str(spec["version"])
            else:
                requirements[(table, name)] = str(spec)
    return requirements


def rewrite(manifest: Path, requirements: dict[tuple[str, str], str], label: str) -> list[str]:
    """Rewrite the manifest in place; return one report line per dependency."""
    report: list[str] = []
    tables = {table for table, _ in requirements}
    section: str | None = None
    current: str | None = None
    output: list[str] = []
    for line in manifest.read_text().splitlines(keepends=True):
        header = SECTION_HEADER.match(line)
        if header:
            section, current = canonical_table(header.group(1).strip()), None
            output.append(line)
            continue
        if section not in tables:
            output.append(line)
            continue
        bare = BARE_REQUIREMENT.match(line)
        opening = TABLE_OPENING.match(line)
        if bare and (section, bare.group(2)) in requirements:
            name, requirement = bare.group(2), requirements[(section, bare.group(2))]
            floor = floor_of(requirement)
            line = f'{bare.group(1)}{name} = "{floor}"{bare.group(4)}'
            report.append(f"{label}: {name} {requirement} -> {floor}")
        elif opening:
            current = opening.group(1)
        if current and (section, current) in requirements and INLINE_VERSION.search(line):
            requirement = requirements[(section, current)]
            floor = floor_of(requirement)
            line = INLINE_VERSION.sub(f'\\1"{floor}"', line, count=1)
            report.append(f"{label}: {current} {requirement} -> {floor}")
        if current and line.rstrip().endswith("}"):
            current = None
        output.append(line)
    manifest.write_text("".join(output))
    verified = direct_requirements(manifest, label)
    for key, requirement in requirements.items():
        if verified.get(key) != floor_of(requirement):
            raise FloorError(f"{label}: {key[1]} did not rewrite to {floor_of(requirement)}")
    return report


def workspace_packages() -> list[Path]:
    """The root package and every workspace member, in manifest order."""
    workspace = tomllib.loads((ROOT / "Cargo.toml").read_text()).get("workspace", {})
    excluded = {str(entry) for entry in workspace.get("exclude", [])}
    members = {
        path
        for pattern in workspace.get("members", [])
        for path in ROOT.glob(str(pattern))
        if (path / "Cargo.toml").is_file() and path.relative_to(ROOT).as_posix() not in excluded
    }
    return [ROOT, *sorted(members)]


def path_dependencies(manifest: Path) -> list[str]:
    """Every relative path this manifest names a dependency by, in table order."""
    parsed = tomllib.loads(manifest.read_text())
    tables = [parsed.get(table, {}) for table in DEPENDENCY_TABLES]
    for sections in parsed.get("target", {}).values():
        tables += [sections.get(table, {}) for table in DEPENDENCY_TABLES]
    return [
        str(spec["path"])
        for specs in tables
        for spec in specs.values()
        if isinstance(spec, dict) and "path" in spec
    ]


def staged_packages() -> list[Path]:
    """The workspace packages and every package they name by path, transitively.

    ``crates/vector`` is excluded from the workspace, so :func:`workspace_packages`
    leaves it out, yet ``crates/sqlite`` dev-depends on it by path and cargo
    resolves the whole graph before a floor is checked: a copy without it
    fails resolution rather than the check. Such a package is staged as it
    ships, its floors unlowered — the check builds workspace members only, so
    lowering a manifest it does not build would narrow the resolve the
    members are checked against.
    """
    packages = workspace_packages()
    staged = {package.resolve() for package in packages}
    pending = list(packages)
    while pending:
        package = pending.pop()
        for relative in path_dependencies(package / "Cargo.toml"):
            target = (package / relative).resolve()
            if target in staged or ROOT not in target.parents:
                continue
            if not (target / "Cargo.toml").is_file():
                continue
            staged.add(target)
            packages.append(target)
            pending.append(target)
    return packages


def stage(package: Path, copy: Path) -> None:
    """Copy what a check of the package needs into the temporary workspace."""
    target = copy / package.relative_to(ROOT)
    if package == ROOT:
        target.mkdir(parents=True, exist_ok=True)
        for name in ("Cargo.toml", *PACKAGE_DIRECTORIES, *PACKAGE_FILES):
            if (package / name).is_dir():
                shutil.copytree(package / name, target / name, ignore=IGNORED)
            elif (package / name).is_file():
                shutil.copy2(package / name, target / name)
    else:
        shutil.copytree(package, target, ignore=IGNORED)


def main() -> int:
    """Rewrite the copy, check it, and report cargo's verdict."""
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(
        description="Check the workspace against every direct dependency's minimum version."
    )
    parser.add_argument("--keep", action="store_true", help="leave the rewritten copy in place")
    parser.add_argument(
        "--all-targets", action="store_true", help="also check tests, examples, and benches"
    )
    args = parser.parse_args()

    copy = Path(tempfile.mkdtemp(prefix="loopctl-floors-"))
    try:
        members = set(workspace_packages())
        for package in staged_packages():
            label = "." if package == ROOT else package.relative_to(ROOT).as_posix()
            if package not in members:
                stage(package, copy)
                print(f"{label}: staged for resolution, floors stay as shipped")
                continue
            requirements = direct_requirements(package / "Cargo.toml", label)
            stage(package, copy)
            for line in rewrite(copy / package.relative_to(ROOT) / "Cargo.toml", requirements, label):
                print(line)
        command = ["cargo", "check", "--workspace", "--all-features"]
        command += ["--all-targets"] if args.all_targets else []
        environment = dict(os.environ, CARGO_TARGET_DIR=str(TARGET_DIR))
        print(f"\n{' '.join(command)}   (in {copy}, CARGO_TARGET_DIR={TARGET_DIR})")
        return subprocess.run(command, cwd=copy, env=environment).returncode
    finally:
        if args.keep:
            print(f"the rewritten copy stays at {copy}")
        else:
            shutil.rmtree(copy, ignore_errors=True)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except FloorError as error:
        print(f"dependency floors: {error}", file=sys.stderr)
        sys.exit(2)
