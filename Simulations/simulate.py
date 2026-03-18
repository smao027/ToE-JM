#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from data_simulation_JM import simulate_JM_base, simulate_JM_base2  # ← 导入刚才的文件


def run_one(I: int,
            opt : str,
            obstime: np.ndarray,
            seed: int,
            out_root: Path,
            miss_rate: float = 0.1):
    """
    运行单个场景并保存数据与元信息。
    opt:     'none' / 'nonph' / 'interaction'
    I:       受试者数量
    obstime: 观测时间点数组
    seed:    随机种子
    out_root: 输出根目录
    fmt:     'csv' | 'parquet' | 'pkl'
    """
    sim_fn = simulate_JM_base 

    # === 运行模拟 ===
    df = sim_fn(I=I, obstime=obstime, miss_rate=miss_rate, opt=opt, seed=seed).copy()
    df["scenario"] = opt
    df["seed"] = seed
    df["I"] = I
    df["J"] = len(obstime)

    # === 组织输出路径 ===
    out_dir = out_root  / f"{opt}" / f"I{I}_J{len(obstime)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    filebase = f"_{opt}_I{I}_J{len(obstime)}_seed{seed}"

    # === 写数据 ===
    out_path = out_dir / f"{filebase}.pkl"
    df.to_pickle(out_path)


    # === 写元信息（方便复现实验） ===
    meta = {
        "I": I,
        "J": len(obstime),
        "obstime": obstime,
        "seed": seed,
        "rows": int(df.shape[0]),
        "cols": list(df.columns),
    }
    with open(out_dir / f"{filebase}.meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[ok] saved: {out_path}")
    return out_path

def main():
    parser = argparse.ArgumentParser(description="Batch runner for JM simulations.")
    parser.add_argument("--scenarios", nargs="+",
                        default=["none", "nonph", "interaction"],
                        help="一个或多个 opt 场景：none / nonph / interaction")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3],
                        help="随机种子列表")
    parser.add_argument("--out", type=str, default="../data/sims",
                        help="输出根目录")
    parser.add_argument("--miss-rate", type=float, default=0.1,
                        help="miss_rate 将原样传给模拟函数（如未使用可忽略）")

    args = parser.parse_args()
    n_sim = 2
    I = 1000
    obstime = [0,1,2,3,4,5,6,7,8,9,10]
    out_root = Path(args.out)

    print(f"[info]  scenarios={args.scenarios}  J={len(obstime)}  seeds={args.seeds}")
    print(f"[info] obstime={obstime[:5]}... (len={len(obstime)})")
    for opt in args.scenarios:
        for seed in args.seeds:
            try:
                run_one(I = I,
                        opt = opt,
                        obstime=obstime,
                        seed=seed,
                        out_root=out_root,
                        miss_rate=args.miss_rate)
            except Exception as e:
                print(f"[error] {opt=} {seed=}: {e}")

if __name__ == "__main__":
    main()
