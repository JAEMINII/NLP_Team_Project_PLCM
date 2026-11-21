"""Prepare an isolated Windows Python environment and verified portable Java 17."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import urllib.request
import venv
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".venv"
JRE = ROOT / "runtime" / "java"
JRE.mkdir(parents=True, exist_ok=True)
if not (ENV / "Scripts" / "python.exe").exists():
    venv.create(ENV, system_site_packages=False, with_pip=True)
PYTHON = ENV / "Scripts" / "python.exe"
subprocess.run([str(PYTHON), "-m", "pip", "install", "--disable-pip-version-check",
                "-r", str(ROOT / "requirements.txt")], check=True)
found = list(JRE.rglob("jvm.dll"))
if not found:
    endpoint = "https://api.adoptium.net/v3/assets/latest/17/hotspot?architecture=x64&image_type=jre&os=windows&vendor=eclipse"
    with urllib.request.urlopen(urllib.request.Request(endpoint, headers={"User-Agent": "PLCM-full/1.0"}), timeout=60) as response:
        asset = json.load(response)[0]
    package = asset["binary"]["package"]
    archive_path = ROOT / "runtime" / "openjdk17-jre.zip"
    with urllib.request.urlopen(package["link"], timeout=60) as response, archive_path.open("wb") as handle:
        while block := response.read(1024 * 1024):
            handle.write(block)
    checksum = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    if checksum != package["checksum"]:
        raise ValueError("Portable Java checksum mismatch")
    with zipfile.ZipFile(archive_path) as archive:
        for item in archive.infolist():
            if not (JRE / item.filename).resolve().is_relative_to(JRE.resolve()):
                raise ValueError("Java archive path traversal")
        archive.extractall(JRE)
    archive_path.unlink()
    (ROOT / "runtime" / "java_download.json").write_text(json.dumps(
        {"java_version": asset["version"]["semver"], "url": package["link"], "sha256": checksum}, indent=2), encoding="utf-8")
    found = list(JRE.rglob("jvm.dll"))
if len(found) != 1:
    raise ValueError("Expected one portable Java VM")
(ROOT / "runtime" / "java_path.txt").write_text(str(found[0].relative_to(ROOT)), encoding="utf-8")
print("Prepared", PYTHON)
