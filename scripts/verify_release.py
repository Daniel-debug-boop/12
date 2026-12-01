#!/usr/bin/env python3
"""Preflight a distributable aivoice build.

    python scripts/verify_release.py                 # source tree only
    ./scripts/release.sh && python scripts/verify_release.py --require-artifacts

Checks that the things a buyer can check without running the app are right:

* pyproject metadata: version, license files, console script, classifiers
* the console-script target exists and really is callable
* MANIFEST.in still names every file the source install needs
* no model weights, audio or archives are inside the Python package
* when dist/ exists: the wheel and sdist ship LICENSE/NOTICE, the entry point
  and Requires-Python, and no weights or audio

Exit 0 when clean, 1 when any check fails. This is a packaging guard, not a
functional test: run `pytest` for behaviour.
"""

from __future__ import annotations

import argparse
import re
import sys
import tarfile
import zipfile
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent
WEIGHT_SUFFIXES = {
    ".onnx",
    ".bin",
    ".pt",
    ".pth",
    ".safetensors",
    ".gguf",
    ".wav",
    ".zip",
    ".ggml",
}
REQUIRED_MANIFEST = [
    "README.md",
    "LICENSE",
    "NOTICE",
    "THIRD_PARTY_LICENSES.md",
    "pyproject.toml",
    "requirements.txt",
    "Dockerfile",
    "config/default.yaml",
    "scripts/install.sh",
    "scripts/bench_tts.py",
    "scripts/verify_release.py",
    "docs/BENCHMARK.md",
    "docs/assets/hero.svg",
    "examples/cloner_openvoice2.py",
]


class Report:
    def __init__(self) -> None:
        self.rows: list[tuple[bool, str, str]] = []

    def check(self, ok: bool, label: str, detail: str = "") -> bool:
        self.rows.append((ok, label, detail))
        return ok

    def print(self) -> None:
        for ok, label, detail in self.rows:
            mark = "ok  " if ok else "FAIL"
            print(f"{mark} {label:<34} {detail}")

    @property
    def failed(self) -> bool:
        return any(not ok for ok, _, _ in self.rows)


def _read_pyproject(report: Report) -> dict:
    path = ROOT / "pyproject.toml"
    if not report.check(path.exists(), "pyproject.toml", str(path)):
        return {}
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        report.check(False, "pyproject.toml parses", str(exc))
        return {}


def _check_metadata(report: Report, meta: dict) -> None:
    project = meta.get("project", {})
    name = project.get("name")
    report.check(name == "aivoice", "distribution name", str(name))

    version = str(project.get("version", ""))
    report.check(bool(re.match(r"^\d+\.\d+\.\d+", version)), "version", version or "missing")

    licenses = project.get("license-files") or []
    report.check(
        sorted(licenses) == ["LICENSE", "NOTICE"],
        "license-files",
        ", ".join(licenses) or "missing",
    )
    for rel in licenses:
        report.check((ROOT / rel).exists(), f"license file {rel}")

    scripts = project.get("scripts", {})
    report.check(
        scripts.get("aivoice") == "aivoice.cli:main",
        "console script",
        str(scripts.get("aivoice")),
    )
    module, _, func = scripts.get("aivoice", ":").partition(":")
    module_file = ROOT / (module.replace(".", "/") + ".py")
    report.check(module_file.exists(), "console-script module", str(module_file.relative_to(ROOT)))
    if module_file.exists():
        source = module_file.read_text(encoding="utf-8")
        report.check(
            re.search(rf"^def {re.escape(func)}\(", source, re.MULTILINE) is not None,
            "console-script function",
            func,
        )

    classifiers = project.get("classifiers", [])
    report.check(
        any(c.startswith("Operating System :: POSIX :: Linux") for c in classifiers),
        "classifier: Linux",
    )
    py_versions = [c.rsplit("::", 1)[-1].strip() for c in classifiers if "Python :: 3." in c]
    report.check(
        {"3.10", "3.11", "3.12", "3.13"}.issubset(set(py_versions)),
        "classifiers: Python 3.10-3.13",
        ", ".join(py_versions),
    )
    requires = str(project.get("requires-python", ""))
    report.check(">=3.10" in requires and "<3.14" in requires, "requires-python", requires)


def _check_manifest(report: Report) -> None:
    manifest = ROOT / "MANIFEST.in"
    if not report.check(manifest.exists(), "MANIFEST.in"):
        return
    text = manifest.read_text(encoding="utf-8")
    for rel in REQUIRED_MANIFEST:
        if rel.endswith(".yaml"):
            pattern = "recursive-include config *.yaml"
        elif rel.startswith("scripts/"):
            pattern = "recursive-include scripts"
        elif rel.startswith("docs/"):
            pattern = "recursive-include docs"
        elif rel.startswith("examples/"):
            pattern = "recursive-include examples *.py"
        else:
            pattern = f"include {rel}"
        report.check(pattern in text, f"manifest: {rel}")
        report.check((ROOT / rel).exists(), f"file exists: {rel}")


def _check_no_weights(report: Report) -> None:
    offenders = [
        str(p.relative_to(ROOT))
        for p in (ROOT / "aivoice").rglob("*")
        if p.is_file() and p.suffix.lower() in WEIGHT_SUFFIXES
    ]
    report.check(not offenders, "no weights inside aivoice/", ", ".join(offenders))


def _check_wheel(report: Report, wheel: Path) -> None:
    with zipfile.ZipFile(wheel) as zf:
        names = zf.namelist()
        weights = [n for n in names if Path(n).suffix.lower() in WEIGHT_SUFFIXES]
        report.check(not weights, f"{wheel.name}: no weights", ", ".join(weights[:3]))
        report.check(
            any("dist-info/entry_points.txt" in n for n in names),
            f"{wheel.name}: entry_points.txt",
        )
        report.check(
            any("dist-info/licenses/LICENSE" in n for n in names),
            f"{wheel.name}: LICENSE",
        )
        report.check(
            any("dist-info/licenses/NOTICE" in n for n in names),
            f"{wheel.name}: NOTICE",
        )
        metadata = next((n for n in names if n.endswith(".dist-info/METADATA")), None)
        if metadata:
            text = zf.read(metadata).decode("utf-8", "replace")
            # setuptools normalises the specifier order: "<3.14,>=3.10".
            requires = next(
                (ln for ln in text.splitlines() if ln.startswith("Requires-Python:")),
                "",
            )
            report.check(
                "3.10" in requires and "3.14" in requires,
                f"{wheel.name}: Requires-Python",
                requires,
            )
            report.check("License-Expression: MIT" in text, f"{wheel.name}: license expression")
        entry = next((n for n in names if n.endswith("dist-info/entry_points.txt")), None)
        if entry:
            report.check(
                "aivoice = aivoice.cli:main" in zf.read(entry).decode("utf-8", "replace"),
                f"{wheel.name}: aivoice entry point",
            )


def _check_sdist(report: Report, sdist: Path) -> None:
    with tarfile.open(sdist) as tf:
        names = tf.getnames()
    weights = [n for n in names if Path(n).suffix.lower() in WEIGHT_SUFFIXES]
    report.check(not weights, f"{sdist.name}: no weights", ", ".join(weights[:3]))
    for rel in (
        "config/default.yaml",
        "scripts/install.sh",
        "scripts/bench_tts.py",
        "scripts/verify_release.py",
        "docs/BENCHMARK.md",
        "docs/assets/hero.svg",
        "README.md",
    ):
        report.check(any(n.endswith("/" + rel) for n in names), f"{sdist.name}: {rel}")


def _check_artifacts(report: Report, dist: Path, required: bool) -> None:
    wheels = sorted(dist.glob("aivoice-*.whl")) if dist.exists() else []
    sdists = sorted(dist.glob("aivoice-*.tar.gz")) if dist.exists() else []
    if not required and not (wheels and sdists):
        report.check(True, "artifacts", "dist/ empty (source-only check)")
        return
    report.check(bool(wheels), "wheel present", str(dist))
    report.check(bool(sdists), "sdist present", str(dist))
    if wheels:
        _check_wheel(report, wheels[-1])
    if sdists:
        _check_sdist(report, sdists[-1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dist", default="dist", help="artifact directory (default dist)")
    ap.add_argument(
        "--require-artifacts",
        action="store_true",
        help="fail when dist/ has no wheel/sdist (use after scripts/release.sh)",
    )
    args = ap.parse_args()

    report = Report()
    meta = _read_pyproject(report)
    if meta:
        _check_metadata(report, meta)
    _check_manifest(report)
    _check_no_weights(report)
    _check_artifacts(report, (ROOT / args.dist).resolve(), args.require_artifacts)
    report.print()
    if report.failed:
        print("\nrelease preflight FAILED", file=sys.stderr)
        return 1
    print("\nrelease preflight OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
