import re
import json
import hashlib
import subprocess
from pathlib import Path
from typing import Optional, Tuple, List, Dict

# ---------------------------
# URL parsing
# ---------------------------
def parse_github_repo_url(repo_url: str) -> Tuple[str, str]:
    m = re.match(r"^https?://github\.com/([^/]+)/([^/]+?)(?:\.git)?/?$", repo_url.strip())
    if not m:
        raise ValueError(f"Invalid GitHub repo URL: {repo_url}")
    return m.group(1), m.group(2)

def run(cmd: List[str], cwd: Optional[Path] = None) -> None:
    p = subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(
            f"Command failed: {' '.join(cmd)}\n"
            f"cwd={cwd}\nstdout:\n{p.stdout}\nstderr:\n{p.stderr}"
        )

def get_default_branch(repo_dir: Path) -> str:
    p = subprocess.run(
        ["git", "symbolic-ref", "refs/remotes/origin/HEAD"],
        cwd=str(repo_dir),
        capture_output=True,
        text=True
    )
    if p.returncode == 0 and p.stdout.strip():
        return p.stdout.strip().split("/")[-1]
    # fallback
    for b in ["main", "master"]:
        p2 = subprocess.run(["git", "rev-parse", f"origin/{b}"], cwd=str(repo_dir),
                            capture_output=True, text=True)
        if p2.returncode == 0:
            return b
    return "main"

def clone_or_update(repo_url: str, repos_dir: Path) -> Path:
    owner, repo = parse_github_repo_url(repo_url)
    repo_path = repos_dir / f"{owner}__{repo}"
    repos_dir.mkdir(parents=True, exist_ok=True)

    if not repo_path.exists():
        run(["git", "clone", "--depth", "1", "--filter=blob:none", repo_url, str(repo_path)])
    else:
        run(["git", "fetch", "--depth", "1", "origin"], cwd=repo_path)
        default_branch = get_default_branch(repo_path)
        run(["git", "reset", "--hard", f"origin/{default_branch}"], cwd=repo_path)

    return repo_path

# ---------------------------
# Indexing
# ---------------------------
INCLUDE_EXTS = {
    ".rs", ".go", ".py", ".java", ".kt", ".ts", ".js", ".sol", ".c", ".cpp", ".h",
    ".toml", ".yaml", ".yml", ".json", ".proto", ".md"
}
EXCLUDE_DIRS = {
    ".git", "node_modules", "target", "build", "dist", "vendor", "bin", "obj", ".idea", ".vscode"
}

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def should_exclude(path: Path) -> bool:
    parts = set(path.parts)
    return any(d in parts for d in EXCLUDE_DIRS)

def build_index(repo_path: Path, out_path: Path, max_bytes: int = 2_000_000) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0

    with out_path.open("w", encoding="utf-8") as w:
        for p in repo_path.rglob("*"):
            if not p.is_file():
                continue
            if should_exclude(p):
                continue
            if p.suffix.lower() not in INCLUDE_EXTS:
                continue
            size = p.stat().st_size
            if size > max_bytes:
                continue

            rel = p.relative_to(repo_path).as_posix()
            digest = sha256_file(p)
            preview = ""
            try:
                preview = p.read_text(encoding="utf-8", errors="ignore")[:300]
            except Exception:
                preview = ""

            rec: Dict[str, object] = {
                "relpath": rel,
                "ext": p.suffix.lower(),
                "bytes": size,
                "sha256": digest,
                "preview": preview
            }
            w.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1

    return n

def github_extraction(repo_url: str, workspace: Path) -> None:
    repos_dir = workspace / "repos"
    indices_dir = workspace / "indices"

    repo_path = clone_or_update(repo_url, repos_dir)
    index_path = indices_dir / repo_path.name / "index.jsonl"

    n = build_index(repo_path, index_path)
    print(f"[OK] repo saved to: {repo_path}")
    print(f"[OK] index saved to: {index_path}")
    print(f"[OK] indexed_files: {n}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python github_extraction.py <github_repo_url>")
        sys.exit(1)

    repo_url = sys.argv[1]
    workspace = Path("./workspace")
    github_extraction(repo_url, workspace)