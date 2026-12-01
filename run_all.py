"""
Run the full processing chain (steps 1-5) from start to finish.

Usage (from the repository folder):
    python run_all.py          # run steps 1, 2, 3, 4, 5
    python run_all.py 3 5      # run only the listed steps

Step 0 (IFS retrieval from ECMWF MARS) is not included: it needs MARS access
and its output is on Zenodo. Inputs and outputs are set in config.py.
Figures are saved to config.FIG_DIR; interactive windows are not opened.
A log with software versions and the printed output of each step is written
to FIG_DIR/run_log.txt.
"""
import os
import platform
import subprocess
import sys
from datetime import datetime
from importlib.metadata import version, PackageNotFoundError

from config import REPO_DIR, FIG_DIR

STEPS = {
    1: "1_process_observations.py",
    2: "2_create_persistence_baseline.py",
    3: "3_process_model.py",
    4: "4_overview_plots.py",
    5: "5_evaluate_forecasts.py",
}

PACKAGES = ["numpy", "pandas", "xarray", "netCDF4", "matplotlib", "seaborn",
            "scikit-learn", "metar-taf-parser-mivek", "openpyxl", "rioxarray", "cartopy"]


def software_versions():
    """Return a text block with the Python and package versions."""
    lines = [f"python {platform.python_version()} ({sys.executable})"]
    for p in PACKAGES:
        try:
            lines.append(f"{p} {version(p)}")
        except PackageNotFoundError:
            lines.append(f"{p} not installed")
    return "\n".join(lines)


def main():
    steps = [int(s) for s in sys.argv[1:]] or list(STEPS)
    os.makedirs(FIG_DIR, exist_ok=True)
    log_path = FIG_DIR / "run_log.txt"

    env = dict(os.environ, MPLBACKEND="Agg")  # save figures without opening windows

    with open(log_path, "w") as log:
        header = f"Run started {datetime.now():%Y-%m-%d %H:%M:%S}\n{software_versions()}\n"
        print(header)
        log.write(header + "\n")

        for n in steps:
            script = STEPS[n]
            print(f"=== Step {n}: {script} ===", flush=True)
            log.write(f"\n=== Step {n}: {script} ===\n")
            result = subprocess.run([sys.executable, script], cwd=REPO_DIR, env=env,
                                    capture_output=True, text=True)
            log.write(result.stdout)
            log.write(result.stderr)
            if result.returncode != 0:
                print(result.stderr)
                print(f"Step {n} failed. See {log_path}")
                sys.exit(result.returncode)
            print(f"Step {n} done.")

    print(f"\nAll steps finished. Log: {log_path}")


if __name__ == "__main__":
    main()
