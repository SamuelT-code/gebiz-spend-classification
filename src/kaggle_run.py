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


def take(jobs, folder):
    """Every worker walks the same list and skips what another one has started."""
    for i, job in enumerate(jobs):
        try:
            (folder / str(i)).touch(exist_ok=False)
        except FileExistsError:
            continue
        yield job


def do(job, files):
    import pandas as pd
    kind, _, name = job.partition(" ")
    if kind == "llm":
        import llm
        return llm.main(pd.read_csv(files / "descriptions.csv", dtype=str), pd.read_csv(files / "categories.csv"))
    if kind == "answers":
        import teacher
        return teacher.run(name, files)
    if kind == "student":
        import student
        return student.run(int(name), files)
    import neural
    d = pd.read_csv(files / "tenders.csv", keep_default_na=False)
    if kind == "train":
        return neural.train(name, d, pd.read_csv(files / "later.csv", keep_default_na=False))
    return neural.curve(name, d)


def work(files):
    import torch
    sys.path.insert(0, str(files))
    Path("taken").mkdir(exist_ok=True)
    for job in take((files / "jobs.txt").read_text().splitlines(), Path("taken")):
        start = time.time()
        try:
            do(job, files)
            print(f"DONE {job}: {(time.time() - start) / 60:.1f} min", flush=True)
        except Exception:
            # keep going, the other jobs do not depend on this one
            print(f"FAILED {job}\n{traceback.format_exc()}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()


def start(files):
    packages = [p for p in (files / "requirements-models.txt").read_text().splitlines() if p and not p.startswith("#")]
    # Kaggle's own torch already fits its GPU driver
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *(p for p in packages if not p.startswith("torch"))], check=True)
    import torch
    gpus = torch.cuda.device_count()
    Path("reports").mkdir(exist_ok=True)
    Path("reports/kaggle_env.txt").write_text("\n".join(
        [f"python {platform.python_version()}", f"gpu {gpus} x {torch.cuda.get_device_name(0)}" if gpus else "gpu none",
         *(f"{n} {version(n)}" for n in (p.split("==")[0] for p in packages))]) + "\n")
    print(Path("reports/kaggle_env.txt").read_text(), flush=True)
    # one worker per GPU, because a trainer that sees two would double the batch size
    workers = [subprocess.Popen([sys.executable, __file__, "worker"],
                                env=os.environ | {"CUDA_VISIBLE_DEVICES": str(i), "TOKENIZERS_PARALLELISM": "false"})
               for i in range(max(gpus, 1))]
    return max(w.wait() for w in workers)


if __name__ == "__main__":
    files = next(Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input")).rglob("jobs.txt")).parent.resolve()
    os.chdir(os.environ.get("KAGGLE_WORKING", "/kaggle/working"))
    work(files) if sys.argv[1:] == ["worker"] else sys.exit(start(files))
