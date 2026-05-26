"""
generate_all_figures.py
-----------------------
Master script to execute the full evaluation pipeline and generate 
all publication-ready figures, tables, and JSON results.
"""

import os
import sys
import subprocess
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def run_script(script_name):
    print("\n" + "="*70)
    print(f"  RUNNING: {script_name}")
    print("="*70)
    script_path = os.path.join(config.EVALUATION_DIR, script_name)
    try:
        # Use sys.executable to ensure it runs with the same python interpreter
        result = subprocess.run([sys.executable, script_path], check=True)
        print(f"\n[SUCCESS] {script_name} completed.")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n[ERROR] {script_name} failed with exit code {e.returncode}.")
        return False
    except FileNotFoundError:
        print(f"\n[ERROR] Script {script_path} not found.")
        return False

def main():
    print("="*70)
    print("  AGRIAI — MASTER EVALUATION PIPELINE")
    print("="*70)
    
    os.makedirs(config.EVALUATION_DIR, exist_ok=True)
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    
    start_time = time.time()
    
    scripts = [
        "paper_metrics.py",
        "plot_confusion_matrices.py",
        "plot_roc_curves.py",
        "plot_training_curves.py",
        "ablation_study.py",
        "gradcam_spectral.py"
    ]
    
    success_count = 0
    for script in scripts:
        if run_script(script):
            success_count += 1
            
    elapsed = time.time() - start_time
    
    print("\n" + "="*70)
    print("  EVALUATION SUMMARY")
    print("="*70)
    print(f"  Total scripts executed: {len(scripts)}")
    print(f"  Successful: {success_count}")
    print(f"  Failed: {len(scripts) - success_count}")
    print(f"  Total time elapsed: {elapsed/60:.2f} minutes")
    print("="*70)
    print(f"  Outputs saved to:\n  - Figures: {config.FIGURES_DIR}\n  - Results: {config.RESULTS_DIR}")
    
    if success_count < len(scripts):
        sys.exit(1)

if __name__ == "__main__":
    main()
