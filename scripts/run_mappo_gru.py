"""Bo sung MAPPO-GRU (MLP noi tiep GRU, khong do thi) vao results/ theo gop y
HDCM 11/12/2026: can mot baseline MAPPO + GRU khong dung do thi de thay rieng tac
dung cua GRU (RQ2).

Cung giao thuc voi scripts/run_v4_matrix.py de so sanh duoc voi 7 phuong phap da co:
  * ngan sach: Easy 500k (training/configs/easy.yaml), Medium 800k, Hard 1M buoc;
  * 10 seed 0..9 moi kich ban (nhu batch A 0..4 + batch B 5..9) = 30 luot;
  * truncated BPTT bptt_len=8 (tu dong vi encoder co use_gru=True).
Sau khi huan luyen:
  * zero-shot fixed_map va density cho ca 5 bien the MAPPO, seed 0..9. Cac bien the
    cu doc tu zero_shot_cache nen khong chay lai; zero_shot_*_all.json duoc ghi lai
    day du ca 5 bien the;
  * architecture_ablation.json ghi lai, them muc "memory_pairs" (MAPPO-GRU vs
    MAPPO-MLP, MAPPO-DGAT vs MAPPO-GAT). So sanh GNN-MAPPO cu khong doi.

Chay (khoang 150-180 gio CPU, ~1,5-2 ngay voi 6 tien trinh):
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m scripts.run_mappo_gru            # 6 tien trinh
    python -m scripts.run_mappo_gru --max-jobs 8 --scenarios easy                  # chi Easy
    python -m scripts.run_mappo_gru --dry-run                                      # chi in ke hoach

Idempotent: luot da co eval_metrics.json se bi bo qua, chay lai lenh de tiep tuc.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

OUT_DIR = "results"
METHOD = "mappo_gru"
N_SEEDS = 10
STEPS = {"easy": None, "medium": 800_000, "hard": 1_000_000}   # None = doc tu configs/easy.yaml (500k)


def run(cmd: list[str], env: dict) -> int:
    print(f"\n{'=' * 70}\n{' '.join(cmd)}\n{'=' * 70}", flush=True)
    return subprocess.run(cmd, env=env).returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", nargs="+", default=list(STEPS), choices=list(STEPS))
    ap.add_argument("--max-jobs", default="6")
    ap.add_argument("--zs-workers", default="3", help="so tien trinh cho buoc zero-shot")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-train", action="store_true", help="chi chay zero-shot + ablation")
    a = ap.parse_args()

    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    py = sys.executable
    t0 = time.time()

    if not a.skip_train:
        for sc in a.scenarios:
            cmd = [py, "-m", "scripts.run_all_experiments", "--scenarios", sc, "--methods", METHOD,
                   "--seeds", str(N_SEEDS), "--out-dir", a.out_dir, "--max-jobs", a.max_jobs, "--no-postprocess"]
            if STEPS[sc]:
                cmd += ["--steps-override", str(STEPS[sc])]
            if a.dry_run:
                cmd += ["--dry-run"]
            rc = run(cmd, env)
            print(f"=== {sc} xong, rc={rc}, t+{(time.time() - t0) / 3600:.1f}h ===", flush=True)
    if a.dry_run:
        return

    for mode in ("fixed_map", "density"):
        run([py, "-m", "scripts.run_zero_shot_all", "--out-dir", a.out_dir, "--scenarios", *a.scenarios,
             "--mode", mode, "--seeds", f"0-{N_SEEDS - 1}", "--workers", a.zs_workers], env)

    sys.path.insert(0, ".")
    from evaluation.ablation import save_ablation_report
    for sc in a.scenarios:
        save_ablation_report(a.out_dir, sc)

    print(f"\nTOAN BO XONG sau {(time.time() - t0) / 3600:.1f} gio.", flush=True)


if __name__ == "__main__":
    main()
