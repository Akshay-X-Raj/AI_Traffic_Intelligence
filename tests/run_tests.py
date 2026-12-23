"""Run each test file in its own process.

Anaconda's MKL numpy and the PyTorch wheel each ship an OpenMP runtime; LAPACK/BLAS calls from statsmodels or numpy
after torch has been imported abort the process ("Fatal Python error: Aborted"). Keeping statsmodels tests and
torch tests in separate processes avoids it without the unsafe KMP_DUPLICATE_LIB_OK switch.
Usage: python tests/run_tests.py
"""
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
rc = 0
for f in sorted((root / "tests").glob("test_*.py")):
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", str(f)], cwd=root)
    rc |= r.returncode
sys.exit(rc)
