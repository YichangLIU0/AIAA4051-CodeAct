"""Restore the pinned official Git checkout from the official repository."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
COMMIT = "d607f56c9cfe9e8632ebaf65dcaf2b4b7fe1c6f8"


def check_checkout(repo):
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if head != COMMIT:
        raise SystemExit(f"Expected {COMMIT} in {repo}, found {head}")
    subprocess.run(["git", "-C", str(repo), "diff", "--exit-code", "HEAD", "--",
                    "scripts/eval/m3tooleval"], check=True)


def main():
    destination = ROOT / "references" / "code-act"
    if not destination.exists():
        destination.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as tmp:
            repo = Path(tmp) / "checkout"
            subprocess.run(["git", "clone", "--quiet", "--no-checkout",
                            "https://github.com/xingyaoww/code-act.git", str(repo)], check=True)
            subprocess.run(["git", "-C", str(repo), "-c", "core.autocrlf=false",
                            "checkout", "--quiet", "--detach", COMMIT], check=True)
            check_checkout(repo)
            try:
                repo.rename(destination)
            except OSError:
                if not destination.is_dir():
                    raise
    check_checkout(destination)
    print(f"Verified M3ToolEval {COMMIT} in {destination}")


if __name__ == "__main__":
    main()
