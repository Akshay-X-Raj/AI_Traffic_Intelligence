"""NLP stage: NER over US Accidents descriptions (blueprint 10.6) and the severity classifier (10.7).

OpenMP rule (HANDOVER §3): Anaconda's MKL (numpy) and PyTorch each bring an OpenMP runtime, and loading both aborts
Python. spaCy's backend (thinc) silently imports torch when it is installed, which triggers exactly that crash. The CPU
pipelines here do not need torch, so importing this package installs an import hook that makes "import torch" raise
ImportError in this process (libraries then behave as if torch were not installed; a None entry in sys.modules is NOT
used because SciPy's array-API helpers break on it). Set NLP_ALLOW_TORCH=1 for a process that genuinely needs torch
(the BERT run), and do not mix that process with numpy linear algebra.
"""
import importlib.abc
import os
import sys


class _BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("torch is disabled in NLP processes (OpenMP rule); set NLP_ALLOW_TORCH=1 to allow it")
        return None


if os.environ.get("NLP_ALLOW_TORCH") != "1" and "torch" not in sys.modules:
    sys.meta_path.insert(0, _BlockTorch())
