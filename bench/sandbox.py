"""Runs a program the model wrote: no network, no access to files, limited time and memory (bubblewrap). Never run it without."""
import shutil
import subprocess

AVAILABLE = shutil.which("bwrap") and shutil.which("prlimit")


def run(program, seconds=15):
    """(finished without an error, the end of what it printed)"""
    box = ["prlimit", "--as=2147483648", f"--cpu={seconds}", "--nproc=4096", "--fsize=10000000", "bwrap", "--unshare-all", "--die-with-parent",
           "--clearenv", "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/bin", "/bin",
           "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", "/tmp", "/usr/bin/python3", "-I", "-"]
    try:
        p = subprocess.run(box, input=program, capture_output=True, text=True, timeout=seconds + 5)
        return p.returncode == 0, (p.stdout + p.stderr)[-300:]
    except subprocess.TimeoutExpired:
        return False, "time limit"
