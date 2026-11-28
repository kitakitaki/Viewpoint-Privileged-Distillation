"""Use the LaTeX builder with matching exclusions for nested build directories.

The upstream builder excludes every `build` directory when copying a project,
but its source digest excludes only the top-level one. Chinese preview PDFs in
a nested project therefore produce a false source-change error. Keep its full
compiler, warning, template and source verification, and match the digest scope
to the actual source-copy scope. The installed skill is left unchanged.
"""

import hashlib
import importlib.util
from pathlib import Path

BUILDER = Path.home() / ".codex/skills/math-modeling-skill.disabled/tools/latex/scripts/latex_paper.py"
spec = importlib.util.spec_from_file_location("latex_builder", BUILDER)
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


def source_digest(main_tex):
    if main_tex.is_symlink():
        raise ValueError("LaTeX main file must not be a symbolic link")
    root = builder._project_root(main_tex)
    builder._reject_symlinks(root)
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        relative = path.relative_to(root)
        if "build" in relative.parts:
            continue
        if path.suffix.casefold() in builder.GENERATED_SUFFIXES:
            continue
        if "".join(path.suffixes[-2:]).casefold() in builder.GENERATED_SUFFIXES:
            continue
        if path.name.endswith((".build.json", ".conversion.json")):
            continue
        digest.update(relative.as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


if __name__ == "__main__":
    builder.source_bundle_sha256 = source_digest
    raise SystemExit(builder.main())
