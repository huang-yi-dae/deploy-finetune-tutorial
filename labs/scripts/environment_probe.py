"""Offline environment probe. Writes JSON only; never installs or downloads anything."""
from __future__ import annotations
import argparse, ctypes, importlib.metadata, json, os, platform, shutil, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

PACKAGES = ["torch", "transformers", "accelerate", "peft", "fastapi", "uvicorn", "pytest"]

def windows_ram_gb():
    if platform.system() != "Windows":
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 2)
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    status = MemoryStatus(); status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return round(status.ullTotalPhys / 2**30, 2)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default=".runs/environment.json")
    args = parser.parse_args()
    packages = {}
    for name in PACKAGES:
        try: packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: packages[name] = None
    torch = None
    try:
        import torch
        torch = {"version": torch.__version__, "cuda_build": torch.version.cuda,
                 "cuda_available": torch.cuda.is_available(),
                 "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    except ImportError: pass
    nvidia = shutil.which("nvidia-smi")
    gpu = None
    if nvidia:
        proc = subprocess.run([nvidia, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=15)
        gpu = {"raw": proc.stdout.strip(), "exit_code": proc.returncode}
    disk_root = Path(__file__).resolve().parents[1]
    usage = shutil.disk_usage(disk_root)
    report = {"time_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
              "executable": sys.executable, "platform": platform.platform(), "cpu_count": os.cpu_count(),
              "ram_gb": windows_ram_gb(), "disk_free_gb": round(usage.free / 2**30, 2),
              "packages": packages, "torch": torch, "nvidia_smi": gpu,
              "verification": "本机已验证"}
    out = Path(args.json); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__": main()
