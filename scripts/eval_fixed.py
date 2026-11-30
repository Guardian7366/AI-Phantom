# scripts/eval_fixed.py
"""
Evalúa un checkpoint en los conjuntos congelados (por lotes) y reporta
SR, intervalo de Wilson 95% y causas de fallo.

Uso:
  python -m scripts.eval_fixed --ckpt results/checkpoints/best_phase1.pt --sets val_v1 test_v1 holdout_v1
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

from ai_phantom.agents.ppo.factory import arch_from_extra, build_model, is_size_agnostic
from ai_phantom.core import load_checkpoint
from ai_phantom.envs.maze import MazeConfig, MazeEnv
from ai_phantom.eval import SET_SPECS, evaluate_cases, load_or_build_set


def default_env_cfg() -> MazeConfig:
    return MazeConfig(
        height=12, width=12, use_walls=True, wall_prob=0.18, max_steps=256, min_manhattan=6,
        include_goal=True, include_visited=True, include_step_channel=True,
        include_dist_channel=True, dist_invert=True, dist_clip=64,
        enable_loop_detection=True, loop_window=16, stagnation_steps=10,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/checkpoints/best_phase1.pt")
    ap.add_argument("--sets", nargs="+", default=["val_v1", "test_v1", "holdout_v1", "test_maze_v1", "holdout_maze_v1", "holdout_24"])
    ap.add_argument("--modes", nargs="+", default=["game", "strict"])
    ap.add_argument("--out", default="results/eval_reports")
    ap.add_argument("--batch", type=int, default=250)
    args = ap.parse_args()

    payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    extra = payload.get("extra", {}) or {}

    cfg = default_env_cfg()
    ck_cfg = extra.get("env_cfg")
    if isinstance(ck_cfg, dict):
        fields = MazeConfig.__dataclass_fields__.keys()
        cfg = MazeConfig(**{**cfg.__dict__, **{k: v for k, v in ck_cfg.items() if k in fields}})

    obs0, _ = MazeEnv(cfg, seed=0).reset(seed=0, phase=1)
    arch, arch_cfg = arch_from_extra(extra)
    model = build_model(arch, tuple(obs0.shape), **arch_cfg)
    load_checkpoint(args.ckpt, model=model, optimizer=None, map_location="cpu", restore_rng=False)
    model.eval()
    print(f"arch={arch} params={sum(p.numel() for p in model.parameters())} dist_channel={cfg.include_dist_channel}")

    report = {"ckpt": args.ckpt, "results": []}
    for name in args.sets:
        if name not in SET_SPECS:
            raise SystemExit(f"set desconocido: {name}")
        fs = load_or_build_set(name)
        if fs.walls.shape[1:] != (cfg.height, cfg.width) and not is_size_agnostic(model):
            print(f"[{name:10s}] omitido: {arch} solo funciona en {cfg.height}x{cfg.width}")
            continue
        for mode in args.modes:
            t0 = time.time()
            r = evaluate_cases(model, fs, cfg, mode=mode, batch=args.batch)
            dt = time.time() - t0
            c = r["causes"]
            print(
                f"[{name:10s} {mode:6s}] n={r['n']:4d} SR={r['sr']:.4f} "
                f"IC95=[{r['ci_low']:.4f}, {r['ci_high']:.4f}] "
                f"timeout={c['timeout']} loop={c['loop']} other={c['other']} "
                f"stretch={r['path_stretch']:.2f} ({dt:.1f}s)"
            )
            report["results"].append(r)

    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, os.path.basename(args.ckpt).replace(".pt", "") + ".json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Reporte: {out}")


if __name__ == "__main__":
    main()
