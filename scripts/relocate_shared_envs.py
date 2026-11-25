#!/usr/bin/env python3
"""Rebase a staged copy of the three model environments on this workstation."""
import argparse
import os
from pathlib import Path
import re
import stat
import tempfile


def relocate(source_home, staging, destination):
    names = ("f2g_pose_work", "sam2_home", "yolo_home")
    originals = [(source_home / name).resolve() for name in names]
    roots = [staging / name for name in names]
    if not re.fullmatch(r"[\w./-]+", str(destination)):
        raise ValueError("Use a destination with shell- and shebang-safe path components")
    for root in roots:
        if (root.resolve() != root or not (root / ".venv/pyvenv.cfg").is_file()
                or any(root.is_relative_to(original) for original in originals)):
            raise ValueError(f"Expected a separate staged environment at {root}")

    changed = 0
    for name, root in zip(names, roots):
        old = os.fsencode(source_home / name)
        new = os.fsencode(destination / name)
        env = root / ".venv"
        files = [env / "pyvenv.cfg", *root.glob("*.sh"), *(env / "bin").iterdir()]
        for site in (env / "lib").glob("python*/site-packages"):
            for pattern in ("*.pth", "*.egg-link", "__editable__*.py", "*.dist-info/direct_url.json"):
                files.extend(site.glob(pattern))
        for path in files:
            if path.is_symlink() or not path.is_file():
                continue
            if not path.resolve().is_relative_to(root):
                raise ValueError(f"Staged path escapes the copy: {path}")
            with path.open("rb") as stream:
                head = stream.read(4096)
                if b"\0" in head:  # Keep native executable entry points intact.
                    continue
                data = head + stream.read()
            if old not in data:
                continue
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
                temp = Path(output.name)
                try:
                    output.write(data.replace(old, new))
                    output.flush()
                    os.fchmod(output.fileno(), stat.S_IMODE(path.stat().st_mode))
                    os.replace(temp, path)  # Avoid changing a hard-linked source file.
                finally:
                    temp.unlink(missing_ok=True)
            changed += 1
        python = env / "bin/python"
        if not python.is_file() or not os.access(python, os.X_OK):
            raise ValueError(f"Missing interpreter at {python}; preserve the /usr/bin/python symlinks")
        if any(python.resolve().is_relative_to(original) for original in originals):
            raise ValueError(f"Shared interpreter still links to the source: {python}")
    return changed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_home", type=Path, help="directory containing original model roots")
    parser.add_argument("staging", type=Path, help="directory containing copied model roots")
    parser.add_argument("destination", type=Path, help="final location of copied model roots")
    args = parser.parse_args()
    paths = (p.expanduser().resolve() for p in (args.source_home, args.staging, args.destination))
    print(f"Updated {relocate(*paths)} staged environment files.")
