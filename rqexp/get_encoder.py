"""Fetch pinned public model artifacts without executing remote code."""

from pathlib import Path
import subprocess
from prepare import digest
from describe import DEFAULT, REV


def download():
    urls = {
        "chat": (DEFAULT, REV),
        "codebert-base": (
            "microsoft/codebert-base",
            "3b0952feddeffad0063f274080e3c23d75e7eb39",
        ),
    }
    for line in Path("weights.sha256").read_text().splitlines():
        expected, name = line.split()
        path = Path(name)
        path.parent.mkdir(exist_ok=True, parents=True)
        repo, revision = urls[path.parent.name]
        part = path if path.exists() else Path(name + ".part")
        if not path.exists():
            print("Downloading", name, flush=True)
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    f"https://huggingface.co/{repo}/resolve/{revision}/{path.name}",
                    "-o",
                    str(part),
                ],
                check=True,
            )
        if digest(part) != expected:
            raise ValueError(f"Checksum failed for {part}. Move it aside and retry.")
        if part != path:
            part.replace(path)


if __name__ == "__main__":
    download()
