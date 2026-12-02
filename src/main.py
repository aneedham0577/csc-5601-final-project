"""
Entrypoint for CSC 5601 Final Project.
If `sbatch` is available, submits scripts/submit_job.sh via Slurm, forwarding
any CLI arguments to src/worker.py. Otherwise, runs src/worker.py directly
in the current shell.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import worker


def main() -> None:
    if shutil.which("sbatch") is not None:
        repo_root = Path(__file__).resolve().parent.parent
        script_path = repo_root / "scripts" / "submit_job.sh"
        (repo_root / "slurm_logs").mkdir(parents=True, exist_ok=True)

        cmd = ["sbatch", str(script_path), *sys.argv[1:]]
        print(f"Submitting Slurm job: {' '.join(cmd)}")
        subprocess.run(cmd, cwd=repo_root, check=True)
    else:
        print("sbatch not found; running experiment directly in the current shell...")
        worker.main()


if __name__ == "__main__":
    main()
