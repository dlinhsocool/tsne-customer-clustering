"""Install the latest libraries into the current environment (used by run.ps1 and run_wsl.sh).

Exit codes: 0 = ready, 12 = CUDA unusable, 20 = this Python cannot install the libraries.
"""
import argparse
import ast
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# import name -> pip name (torch is handled separately)
CORE = {
    "numpy": "numpy", "pandas": "pandas", "scipy": "scipy", "sklearn": "scikit-learn",
    "umap": "umap-learn", "hdbscan": "hdbscan", "openTSNE": "openTSNE", "streamlit": "streamlit",
}
ALIASES = {
    "PIL": "Pillow", "cv2": "opencv-python", "dotenv": "python-dotenv", "yaml": "PyYAML",
    "bs4": "beautifulsoup4", "fitz": "pymupdf", "gi": "PyGObject", "skimage": "scikit-image",
    "dateutil": "python-dateutil", "Crypto": "pycryptodome",
}
TORCH_FAMILY = ("torch", "torchvision", "torchaudio")
NEVER_INSTALL = {
    "cuml", "cudf", "cupy",  # optional RAPIDS, check only
    "__future__", "fcntl", "grp", "msvcrt", "pwd", "readline", "resource", "termios", "winreg", "winsound",
    "pkg_resources", "distutils",
}
SKIP_DIRS = {".git", ".venv", "venv", "env", "__pycache__", ".idea", ".vscode",
             "node_modules", "build", "dist", ".mypy_cache", ".pytest_cache"}

# Newest first. Update when PyTorch publishes a new CUDA index.
CUDA_TAGS = ("cu134", "cu132", "cu130", "cu128", "cu126")
INDEX = "https://download.pytorch.org/whl/"


# Short network limits so that an offline run does not hang for long.
NETWORK = ["--disable-pip-version-check", "--retries", "2", "--timeout", "15"]


# pip lines that carry no useful information. Large downloads, warnings and errors stay visible.
NOISE = re.compile(r"\s*(Collecting |Requirement already satisfied|Using cached |Looking in |"
                   r"Downloading .*(\.metadata| kB\)| bytes\))|Attempting uninstall|Found existing installation|"
                   r"Uninstalling |Successfully uninstalled )")


def tidy(line):
    """Shorten one line of pip output; None = hide it."""
    if not line.strip() or NOISE.match(line):
        return None
    if line.startswith("Installing collected packages:"):
        return "Installing %d packages..." % len(line.split(":", 1)[1].split(","))
    if line.startswith("Successfully installed "):
        return "[OK] Installed %d packages." % len(line.split()[2:])
    return line.rstrip()


def pip(*args):
    command = [sys.executable, "-m", "pip", *args, *NETWORK]
    if args[0] == "install":
        command += ["--progress-bar", "off"]
    print("[RUN] pip", " ".join(args), flush=True)
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               universal_newlines=True, errors="replace")
    for line in process.stdout:
        text = tidy(line)
        if text is not None:
            print("    " + text, flush=True)
    return process.wait() == 0


def step(title):
    print(f"\n===== {title} =====", flush=True)


def pending_changes(args):
    """What would 'pip install <args>' change? [] = nothing, None = the check failed."""
    handle, report = tempfile.mkstemp(suffix=".json")
    os.close(handle)
    try:
        command = [sys.executable, "-m", "pip", "install", "--dry-run", "--quiet", "--report", report, *args, *NETWORK]
        if subprocess.run(command).returncode != 0:
            return None
        with open(report, encoding="utf-8") as f:
            return [f"{i['metadata']['name']} {i['metadata']['version']}" for i in json.load(f)["install"]]
    finally:
        os.remove(report)


def ensure(label, *args):
    """Check first; run pip install only when something is missing or outdated."""
    print(f"[CHECK] {label}", flush=True)
    changes = pending_changes(args)
    if changes is None:
        return False
    if not changes:
        print(f"[OK] {label}: up to date, nothing to install.")
        return True
    print(f"[*] {len(changes)} package(s) to install/update:")
    for i in range(0, len(changes), 4):
        print("    " + ", ".join(changes[i:i + 4]))
    return pip("install", *args)


def latest_version(name, tag):
    """Newest build for this Python on this index (no wheel download), or None."""
    command = [sys.executable, "-m", "pip", "index", "versions", name, "--index-url", INDEX + tag, *NETWORK]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True)
    match = re.search(r"^\S+ \((\S+)\)", result.stdout, re.MULTILINE)
    return match.group(1) if result.returncode == 0 and match else None


def importable(name):
    return subprocess.run([sys.executable, "-c", "import " + name],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def python_ok(code):
    return subprocess.run([sys.executable, "-X", "faulthandler", "-c", code]).returncode == 0


def is_stdlib(name):
    if name in sys.builtin_module_names:
        return True
    if hasattr(sys, "stdlib_module_names"):  # Python 3.10+
        return name in sys.stdlib_module_names
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return False
    origin = str(getattr(spec, "origin", "") or "")
    if origin in ("built-in", "frozen"):
        return True
    return origin.startswith(sysconfig.get_paths()["stdlib"]) and "-packages" not in origin


def scan_imports():
    """Return (all imported top-level names, names that belong to the project itself)."""
    imports, local = set(), set()
    for path in ROOT.rglob("*.py"):
        parts = path.relative_to(ROOT).parts
        if any(p in SKIP_DIRS for p in parts):
            continue
        local.update(parts[:-1])
        local.add(path.stem)
        try:
            tree = ast.parse(path.read_text(encoding="utf-8-sig", errors="ignore"))
        except (SyntaxError, ValueError) as exc:
            print(f"[WARN] Skipped unparsable file {path}: {exc}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imports.add(node.module.split(".")[0])
    return imports, local


def extra_packages(imports, local):
    """Third-party imports of the project that are not in CORE: {import name: pip name}."""
    try:
        from importlib.metadata import packages_distributions  # Python 3.10+
        installed = packages_distributions()
    except ImportError:
        installed = {}
    extras = {}
    for name in sorted(imports - local - set(CORE) - set(TORCH_FAMILY) - NEVER_INSTALL):
        if is_stdlib(name):
            continue
        if name in ALIASES:
            extras[name] = ALIASES[name]
        elif name in installed:
            extras[name] = installed[name][0]
        elif importlib.util.find_spec(name) is None:
            extras[name] = name
    return extras


def driver_cuda_version():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    out = subprocess.run([exe], stdout=subprocess.PIPE, universal_newlines=True).stdout
    match = re.search(r"CUDA(?: UMD)? Version\s*:\s*(\d+)\.(\d+)", out)
    return (int(match.group(1)), int(match.group(2))) if match else None


def installed_version(name):
    """Installed version of a distribution, or "" when it is not installed."""
    code = ("try:\n from importlib.metadata import version; print(version(%r))\n"
            "except Exception:\n pass" % name)
    return subprocess.run([sys.executable, "-c", code], stdout=subprocess.PIPE,
                          universal_newlines=True).stdout.strip()


def latest_builds(tag, names):
    """{name: newest version} on this index, or None when one of them has no build."""
    builds = {n: latest_version(n, tag) for n in names}
    return builds if all(builds.values()) else None


def install_torch_from(tag, builds):
    """Install only if needed, without uninstalling first: pip keeps the old build if the download fails."""
    names = list(builds)
    if all(installed_version(n) == v and importable(n) for n, v in builds.items()):
        print(f"[OK] PyTorch {installed_version('torch')}: up to date, nothing to install.")
        return True
    source = ["--index-url", INDEX + tag]
    current = installed_version("torch")
    if current and not current.endswith("+" + tag):
        # Another build with a similar version: force the swap, then add any missing dependencies.
        if not pip("install", "--force-reinstall", "--no-deps", *names, *source):
            return False
    return pip("install", "--upgrade", *names, *source)


# A real GPU operation: is_available() alone can be True on a GPU the build no longer supports.
CUDA_PROBE = ("import torch; assert torch.cuda.is_available(); "
              "x = torch.ones(8, device='cuda'); assert (x @ x).item() == 8; "
              "print('[OK] CUDA', torch.__version__, torch.cuda.get_device_name(0))")


def current_torch_works(mode, names):
    if not all(importable(n) for n in names):
        return False
    return mode == "cpu" or python_ok(CUDA_PROBE)


def install_torch(mode, names):
    if mode == "cpu":
        builds = latest_builds("cpu", names)
        if builds and install_torch_from("cpu", builds):
            return
        if current_torch_works(mode, names):
            print("[WARN] Could not update PyTorch; keeping the installed version.")
            return
        sys.exit(20)
    driver = driver_cuda_version()
    tags = [t for t in CUDA_TAGS if driver is None or (int(t[2:-1]), int(t[-1])) <= driver]
    # Remember builds that installed but could not run, to avoid downloading them again.
    bad_file = Path(sys.prefix) / f"cuda_bad_{driver}.txt"
    bad = set(bad_file.read_text().split()) if bad_file.exists() else set()
    installed_any = False
    for tag in tags:
        if tag in bad:
            continue
        builds = latest_builds(tag, names)
        if not builds:
            print(f"[INFO] No usable {tag} build (or the index is unreachable).")
            continue
        if install_torch_from(tag, builds):
            installed_any = True
            if python_ok(CUDA_PROBE):
                bad_file.write_text(" ".join(sorted(bad)))
                return
            bad.add(tag)
        elif current_torch_works(mode, names):
            print("[WARN] Could not update PyTorch; keeping the installed version.")
            return
    if current_torch_works(mode, names):
        print("[WARN] Could not update PyTorch; keeping the installed version.")
        return
    if bad_file.exists():  # nothing worked: retry everything next run
        bad_file.unlink()
    if not tags:
        print("[ERROR] The NVIDIA driver is too old. Update the driver.")
        sys.exit(12)
    sys.exit(12 if installed_any else 20)


def cuml_package(mode):
    """RAPIDS cuML exists only for Linux/WSL2 with an NVIDIA GPU and Python 3.11+."""
    if mode != "cuda" or not sys.platform.startswith("linux") or sys.version_info < (3, 11):
        return None
    driver = driver_cuda_version()
    if driver is None or driver[0] < 12:
        return None
    return "cuml-cu13>=26" if driver[0] >= 13 else "cuml-cu12>=26"


def install_core(mode):
    cuml = cuml_package(mode)
    if cuml:
        # Resolved together so numpy, pandas, ... stay compatible with cuML. "only-if-needed"
        # keeps shared CUDA packages where PyTorch pinned them, so later runs change nothing.
        if ensure("core libraries + cuML", "--upgrade", "--only-binary=:all:", cuml, *CORE.values()):
            return
        print("[WARN] cuML could not be installed; continuing without it.")
    if not ensure("core libraries", "--upgrade", "--upgrade-strategy", "eager", "--only-binary=:all:", *CORE.values()):
        if not all(importable(name) for name in CORE):
            print("[ERROR] Core libraries are missing and could not be installed.")
            sys.exit(20)
        print("[WARN] Could not update the core libraries; using the installed versions.")


def report_cuml():
    result = subprocess.run([sys.executable, "-c", "from cuml.manifold import UMAP"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    if result.returncode == 0:
        print("[OK] cuML is ready: UMAP can run on the GPU.")
    elif not sys.platform.startswith("linux"):
        print("[INFO] cuML supports only Linux/WSL2; UMAP runs on CPU here.")
    else:
        lines = result.stdout.strip().splitlines()
        print("[WARN] cuML cannot be used, UMAP runs on CPU. Reason:", lines[-1] if lines else "unknown")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("cuda", "cpu"), required=True)
    mode = parser.parse_args().mode
    print(f"[*] Interpreter: {sys.executable} ({sys.version.split()[0]}), mode={mode}", flush=True)

    imports, local = scan_imports()

    # 1) Core libraries first: an unsupported Python fails here, before the large torch download.
    missing = [name for name in CORE if not importable(name)]
    print("[*] Missing core libraries:", ", ".join(missing) if missing else "none", flush=True)
    pip_version = tuple(int(x) for x in re.findall(r"\d+", installed_version("pip"))[:2])
    if pip_version < (22, 2):  # too old for --dry-run --report
        pip("install", "--upgrade", "pip")
    step("1/4 Core libraries")
    if not ensure("pip and wheel", "--upgrade", "pip", "wheel"):
        print("[WARN] Could not check or update pip and wheel.")
    install_core(mode)

    # 2) PyTorch, only once per environment, from the matching index.
    step("2/4 PyTorch")
    install_torch(mode, [n for n in TORCH_FAMILY if n == "torch" or n in imports])

    # 3) Any other library the project imports.
    step("3/4 Other libraries used by the project")
    # Resolve each one together with the core libraries (and cuML), so that their version limits
    # still apply. Example: cuML caps numba, and upgrading numba alone would break that cap.
    base = list(CORE.values())
    cuml = cuml_package(mode)
    if cuml and installed_version(cuml.split(">=")[0]):
        base.insert(0, cuml)
    for name, dist in extra_packages(imports, local).items():
        if not ensure(dist, "--upgrade", "--prefer-binary", dist, *base):
            if importable(name):
                print(f"[WARN] Could not update {dist}; using the installed version.")
            else:
                print(f"[WARN] Could not install {dist} (needed by 'import {name}').")

    # 4) Verify.
    step("4/4 Verify")
    for name in [*CORE, "torch"]:
        if not python_ok(f"import {name}; print('[OK] Imported {name}')"):
            sys.exit(20)
    if mode == "cuda" and not python_ok(CUDA_PROBE):
        sys.exit(12)
    report_cuml()


if __name__ == "__main__":
    main()
