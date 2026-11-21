"""Check actual pinned packages and Java before starting a long notebook run."""
import importlib.metadata
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
problems = []
for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
    if "==" not in line:
        continue
    name, expected = line.split("==", 1)
    try:
        actual = importlib.metadata.version(name)
        if actual != expected:
            problems.append(f"{name}: expected {expected}, found {actual}")
    except importlib.metadata.PackageNotFoundError:
        problems.append(f"{name}: missing")
try:
    from data_runtime import tokenizer_runtime
    tokenizer_runtime()
except (ImportError, FileNotFoundError, ValueError) as error:
    problems.append(str(error))
if problems:
    print("Environment preparation required:", *problems, sep="\n")
    sys.exit(1)
print("Python packages and portable Java preflight passed")
