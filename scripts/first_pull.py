"""First WSL checkout from a fetched origin/main. Back up untracked scaffolding."""

import subprocess
import tempfile
from pathlib import Path


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def main():
    if Path(git("rev-parse", "--show-toplevel")).resolve() != Path.cwd():
        raise SystemExit("Run from the repository root")
    if git("branch", "--show-current") != "main":
        raise SystemExit("Switch to main first")
    ref = git("rev-parse", "origin/main")
    existing = (
        subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", "HEAD"], capture_output=True
        ).returncode
        == 0
    )
    if existing:
        if subprocess.run(
            ["git", "merge-base", "--is-ancestor", "HEAD", ref]
        ).returncode:
            raise SystemExit("Local commits diverge from origin/main. No changes made.")
        paths = git("diff", "--name-only", "--diff-filter=A", "-z", "HEAD", ref)
    else:
        paths = git("ls-tree", "--name-only", "-rz", ref)
    conflicts = []
    for entry in filter(None, paths.split("\0")):
        path = Path(entry)
        if not path.exists() and not path.is_symlink():
            continue
        if (
            not path.is_file()
            or path.is_symlink()
            or not path.resolve().is_relative_to(Path.cwd())
        ):
            raise SystemExit(f"Unexpected path {path}. No changes made.")
        if git("ls-files", "--", entry):
            raise SystemExit(
                f"Staged file {entry}. No changes made. Review git status."
            )
        conflicts.append(path)
    if conflicts:
        backup = Path(
            tempfile.mkdtemp(prefix="folding-scaffold-", dir=Path.cwd().parent)
        )
        print("Backing up overlapping files to", backup, flush=True)
        for p in conflicts:
            destination = backup / p
            destination.parent.mkdir(parents=True, exist_ok=True)
            p.rename(destination)
    subprocess.run(["git", "merge", "--ff-only", ref], check=True)
    subprocess.run(
        ["git", "branch", "--set-upstream-to=origin/main", "main"], check=True
    )
    print("Checked out", git("rev-parse", "--short", "HEAD"))


if __name__ == "__main__":
    main()
