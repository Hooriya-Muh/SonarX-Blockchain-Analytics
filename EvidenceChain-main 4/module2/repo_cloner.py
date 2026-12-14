"""
repo_cloner.py — GitHub Repository Cloner + File Indexer

Uses blobless shallow clone (--depth=1 --filter=blob:none) so only the directory
tree is downloaded upfront. File contents are fetched on-demand when actually read,
which saves significant bandwidth on large monorepos (e.g. polkadot-sdk).

After cloning, builds a file index (index.jsonl) under:
    workspace/{chain}/indices/{org}__{repo}/index.jsonl

The index stores relpath, extension, size, sha256, and a 300-char preview for
every source file. path_b_extractor.py reads this index instead of rglob-ing
the entire repo on every run.
"""

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# File index configuration
# ---------------------------------------------------------------------------

# Extensions included in the index
INCLUDE_EXTS = {
    ".rs", ".go", ".py", ".java", ".kt", ".ts", ".js", ".sol",
    ".c", ".cpp", ".h", ".toml", ".yaml", ".yml", ".json", ".proto", ".md",
}

# Directories excluded from indexing
EXCLUDE_DIRS = {
    ".git", "node_modules", "target", "build", "dist",
    "vendor", "bin", "obj", ".idea", ".vscode",
}

# Files larger than this are skipped (2 MB)
MAX_FILE_BYTES = 2_000_000


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_github_url(url: str) -> tuple[str, str]:
    """
    Extract (owner, repo) from a GitHub URL.
    Raises ValueError on invalid input.
    """
    m = re.match(
        r"^https?://github\.com/([^/]+)/([^/]+?)(?:\.git)?/?$",
        url.strip(),
    )
    if not m:
        raise ValueError(f"Invalid GitHub repo URL: {url}")
    return m.group(1), m.group(2)


def _run(cmd: list[str], cwd: Optional[Path] = None) -> None:
    """Run a subprocess command, raise RuntimeError on failure."""
    result = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed: {' '.join(cmd)}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )


def _get_default_branch(repo_dir: Path) -> str:
    """Detect the default branch name (main / master / other)."""
    result = subprocess.run(
        ["git", "symbolic-ref", "refs/remotes/origin/HEAD"],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
    )
    if result.returncode == 0 and result.stdout.strip():
        return result.stdout.strip().split("/")[-1]

    # Fallback: try common branch names
    for branch in ("main", "master"):
        check = subprocess.run(
            ["git", "rev-parse", f"origin/{branch}"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
        )
        if check.returncode == 0:
            return branch
    return "main"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1_048_576), b""):
            h.update(chunk)
    return h.hexdigest()


def _should_exclude(path: Path) -> bool:
    return bool(set(path.parts) & EXCLUDE_DIRS)


# ---------------------------------------------------------------------------
# Clone / update
# ---------------------------------------------------------------------------

def _clone_or_update(github_url: str, repos_dir: Path) -> Path:
    """
    Blobless shallow clone or update an existing clone.

    --depth=1            : only the latest commit snapshot (no history)
    --filter=blob:none   : skip downloading file contents upfront;
                           blobs are fetched on-demand when files are read.
    Together these minimise initial download while keeping the full file tree.
    """
    owner, repo = _parse_github_url(github_url)
    repo_dir = repos_dir / f"{owner}__{repo}"
    repos_dir.mkdir(parents=True, exist_ok=True)

    if not repo_dir.exists():
        print(f"[repo_cloner] Cloning {github_url} (blobless, depth=1) ...")
        _run([
            "git", "clone",
            "--depth", "1",
            "--filter=blob:none",
            github_url,
            str(repo_dir),
        ])
        print(f"[repo_cloner] Clone complete → {repo_dir}")
    else:
        print(f"[repo_cloner] Repo exists — fetching latest ...")
        _run(["git", "fetch", "--depth=1", "origin"], cwd=repo_dir)
        branch = _get_default_branch(repo_dir)
        _run(["git", "reset", "--hard", f"origin/{branch}"], cwd=repo_dir)
        print(f"[repo_cloner] Updated to origin/{branch}")

    return repo_dir


# ---------------------------------------------------------------------------
# File index
# ---------------------------------------------------------------------------

def _build_index(repo_dir: Path, index_path: Path) -> int:
    """
    Walk the repository and write one JSON record per eligible source file.

    Each record:
        relpath  — path relative to repo root (POSIX)
        ext      — file extension (lowercase)
        bytes    — file size in bytes
        sha256   — content hash (for change detection)
        preview  — first 300 chars of text content

    Returns the number of files indexed.
    """
    index_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    with index_path.open("w", encoding="utf-8") as out:
        for file_path in repo_dir.rglob("*"):
            if not file_path.is_file():
                continue
            if _should_exclude(file_path):
                continue
            if file_path.suffix.lower() not in INCLUDE_EXTS:
                continue

            size = file_path.stat().st_size
            if size > MAX_FILE_BYTES:
                continue

            try:
                preview = file_path.read_text(encoding="utf-8", errors="ignore")[:300]
            except OSError:
                preview = ""

            record = {
                "relpath": file_path.relative_to(repo_dir).as_posix(),
                "ext": file_path.suffix.lower(),
                "bytes": size,
                "sha256": _sha256(file_path),
                "preview": preview,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    return count


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def clone_repo(
    github_url: str,
    repos_dir: Path,
    indices_dir: Path,
    skip_if_exists: bool = False,
) -> tuple[Path, Path]:
    """
    Clone (or update) a GitHub repository and build its file index.

    Args:
        github_url:      Full GitHub repository URL.
        repos_dir:       workspace/{chain}/repos/ directory.
        indices_dir:     workspace/{chain}/indices/ directory.
        skip_if_exists:  If True and the repo + index already exist, skip everything.

    Returns:
        (repo_dir, index_path)
    """
    owner, repo_name = _parse_github_url(github_url)
    repo_dir = repos_dir / f"{owner}__{repo_name}"
    index_path = indices_dir / f"{owner}__{repo_name}" / "index.jsonl"

    # Skip both clone and index rebuild if requested
    if skip_if_exists and repo_dir.exists() and index_path.exists():
        print(f"[repo_cloner] Skipping — repo and index already exist: {repo_dir.name}")
        return repo_dir, index_path

    # Clone or update
    repo_dir = _clone_or_update(github_url, repos_dir)

    # Build (or rebuild) the file index
    print(f"[repo_cloner] Building file index ...")
    n = _build_index(repo_dir, index_path)
    print(f"[repo_cloner] Index: {n} files → {index_path}")

    return repo_dir, index_path
