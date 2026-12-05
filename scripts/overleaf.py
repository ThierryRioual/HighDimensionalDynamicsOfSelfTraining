"""Build, compare, or export a manuscript without changing an Overleaf checkout."""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPTS = ("binary_self_training", "class_covariance", "discontinuous_first_order")
IGNORED_DIRS = {"build", "__pycache__", ".git", ".vscode"}
SOURCE_SUFFIXES = {".tex", ".bib", ".sty", ".cls", ".bst", ".bbx", ".cbx", ".def",
                   ".cfg", ".tikz", ".pdf", ".png", ".jpg", ".jpeg", ".eps", ".svg"}


def sources(directory):
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory)
        if any(part in IGNORED_DIRS for part in relative.parts):
            continue
        if path.is_symlink() or not path.is_file():
            continue
        if relative == Path("main.pdf") or path.suffix.lower() not in SOURCE_SUFFIXES:
            continue
        yield path, relative


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("build", "compare", "export"):
        subcommand = commands.add_parser(command)
        subcommand.add_argument("manuscript", choices=MANUSCRIPTS)
        if command == "compare":
            subcommand.add_argument("clone", type=Path)
        if command == "export":
            subcommand.add_argument("zip", type=Path)
    args = parser.parse_args()
    local = ROOT / "manuscripts" / args.manuscript

    if args.command == "build":
        return subprocess.run(
            ["latexmk", "-pdf", "-outdir=build", "-interaction=nonstopmode",
             "-halt-on-error", "main.tex"], cwd=local, check=False
        ).returncode

    if args.command == "export":
        args.zip.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(args.zip, "x", compression=ZIP_DEFLATED) as archive:
            for path, relative in sources(local):
                archive.write(path, relative.as_posix())
        print(args.zip)
        return 0

    clone = args.clone.resolve()
    if not (clone / ".git").exists():
        parser.error("compare requires the root of the separate Overleaf Git clone")
    with tempfile.TemporaryDirectory(prefix="overleaf-compare-") as work:
        directory = Path(work)
        for label, tree in (("overleaf", clone), ("local", local)):
            (directory / label).mkdir()
            for path, relative in sources(tree):
                destination = directory / label / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)
        return subprocess.run(
            ["git", "diff", "--no-index", "--no-ext-diff", "--", "overleaf", "local"],
            cwd=directory, check=False,
        ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
