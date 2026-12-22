"""The script Kaggle runs: installs the pinned packages, then does every job in jobs.txt. Prints no scores."""
import gc
import os
import platform
import subprocess
import sys
import time
import traceback
from importlib.metadata import version
from pathlib import Path

# with two GPUs the trainer would double the batch size
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

FILES = next(Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input")).rglob("jobs.txt")).parent
packages = [p for p in (FILES / "requirements-models.txt").read_text().splitlines() if p and not p.startswith("#")]
# Kaggle's own torch already fits its GPU driver
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *(p for p in packages if not p.startswith("torch"))], check=True)
sys.path.insert(0, str(FILES))
os.chdir(os.environ.get("KAGGLE_WORKING", "/kaggle/working"))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

Path("reports").mkdir(exist_ok=True)
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
Path("reports/kaggle_env.txt").write_text("\n".join(
    [f"python {platform.python_version()}", f"gpu {gpu}", *(f"{n} {version(n)}" for n in (p.split("==")[0] for p in packages))]) + "\n")
print(Path("reports/kaggle_env.txt").read_text(), flush=True)


def do(job):
    kind, _, name = job.partition(" ")
    if kind == "llm":
        import llm
        return llm.main(pd.read_csv(FILES / "descriptions.csv", dtype=str), pd.read_csv(FILES / "categories.csv"))
    import neural
    d = pd.read_csv(FILES / "tenders.csv", keep_default_na=False)
    if kind == "train":
        return neural.train(name, d, pd.read_csv(FILES / "later.csv", keep_default_na=False))
    return neural.curve(name, d)


for job in (FILES / "jobs.txt").read_text().splitlines():
    start = time.time()
    try:
        do(job)
        print(f"DONE {job}: {(time.time() - start) / 60:.1f} min", flush=True)
    except Exception:
        # keep going, the other jobs do not depend on this one
        print(f"FAILED {job}\n{traceback.format_exc()}", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
