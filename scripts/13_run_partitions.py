"""Rerun the reading-time analysis (scripts 05-12) on each stage-2 partition.

Run from anywhere (after 04_build_analysis_table.py and 04b_build_partitions.py):
    python scripts/13_run_partitions.py [variant ...] [--n-perm 10000]
Default variants: leiden_g2 leiden_g4 infomap (the three partitions fixed in docs/analysis_table_plan.md).
For each variant: activate it (cues only), run scripts 05-12, and copy their outputs to
    results/by_partition/<variant>/   tables, figures and the printed log of every script
The scripts' own output files (results/tables/*.csv, data/interim/geco/switch_*.parquet, ...) are
overwritten by every variant; after the run they hold the last variant.
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ["05_switch_variable", "06_token_outcomes", "07_fit_models", "08_model_checks",
           "09_same_class_models", "10_permutation_test", "11_context_scope", "12_switch_boundary_interaction"]
TAKES_N_PERM = {"10_permutation_test", "11_context_scope"}
TABLES = ["models_en", "model_checks_vif_en", "model_checks_switch_en", "models_same_class_en", "permutation_en",
          "models_context_en", "permutation_context_en", "switch_boundary_interaction_en"]
FIGURES = ["model_residuals_en", "permutation_en"]


def run(args: list[str], log: Path) -> None:
    start = time.time()
    done = subprocess.run([sys.executable, *args], capture_output=True, text=True, cwd=ROOT)
    log.write_text(done.stdout + ("\n--- stderr ---\n" + done.stderr if done.stderr.strip() else ""))
    print(f"  {Path(args[0]).stem}: {'ok' if done.returncode == 0 else 'FAILED'} ({time.time() - start:.0f}s)", flush=True)
    if done.returncode != 0:
        print(done.stderr[-3000:])
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("variants", nargs="*", default=["leiden_g2", "leiden_g4", "infomap"])
    parser.add_argument("--n-perm", type=int, default=10_000)
    args = parser.parse_args()
    for variant in args.variants:
        out = ROOT / "results" / "by_partition" / variant
        out.mkdir(parents=True, exist_ok=True)
        print(f"== {variant}", flush=True)
        run(["scripts/04b_build_partitions.py", "--use", variant], out / "log_04b_use.txt")
        for script in SCRIPTS:
            extra = [str(args.n_perm)] if script in TAKES_N_PERM else []
            run([f"scripts/{script}.py", *extra], out / f"log_{script}.txt")
        for name in TABLES:
            shutil.copy(ROOT / "results" / "tables" / f"{name}.csv", out / f"{name}.csv")
        for name in FIGURES:
            shutil.copy(ROOT / "results" / "figures" / f"{name}.png", out / f"{name}.png")


if __name__ == "__main__":
    main()
