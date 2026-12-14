"""Run a command and print its peak memory:  python tools/bench/peakmem.py <command...>"""
import resource
import subprocess
import sys

r = subprocess.call(sys.argv[1:])
print(f"peak memory {resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024} MB", flush=True)
sys.exit(r)
