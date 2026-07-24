import subprocess
import sys
from pathlib import Path
from datetime import datetime


BASE_DIR = Path(__file__).resolve().parent.parent


PIPELINE = [
    "data/reload_data.py",
    "etl/extract.py",
    "etl/transform.py",
    "etl/load.py",
    "ml/preprocess.py",
    "ml/train.py",
    "ml/evaluate.py",
    "monitoring/drift_report.py"
]


def run_script(script_path: str):

    script = BASE_DIR / script_path

    print("=" * 70)
    print(f"Running: {script_path}")
    print("=" * 70)

    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=BASE_DIR,
        check=True
    )

    return result.returncode == 0


def run_pipeline():

    start = datetime.now()

    print("\n")
    print("=" * 70)
    print("SHOPPERS INTENT MLOPS RETRAIN PIPELINE")
    print("=" * 70)
    print(f"Started : {start}")
    print("=" * 70)

    try:

        for script in PIPELINE:

            run_script(script)

        end = datetime.now()

        print("\n")
        print("=" * 70)
        print("PIPELINE COMPLETED SUCCESSFULLY")
        print("=" * 70)
        print(f"Started : {start}")
        print(f"Finished: {end}")
        print(f"Duration: {end - start}")
        print("=" * 70)

    except subprocess.CalledProcessError as e:

        print("\n")
        print("=" * 70)
        print("PIPELINE FAILED")
        print("=" * 70)
        print(f"Script : {script}")
        print(f"Exit Code : {e.returncode}")
        print("=" * 70)

        raise


if __name__ == "__main__":
    run_pipeline()