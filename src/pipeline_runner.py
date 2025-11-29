# src/pipeline_runner.py

import subprocess

def run_pipeline():
    """
    Run the ML pipeline (model_training.py)
    """
    subprocess.run(["python", "src/model_training.py"], check=True)

if __name__ == "__main__":
    run_pipeline()
