"""Evalúa el comportamiento de persecución (percepción parcial + jugador con energía).

No necesita torch ni el checkpoint: el piloto es un BFS voraz hacia el objetivo
CREÍDO por el cerebro (el mismo punto que luego recibirá la política RL).
Uso:  python scripts/eval_chase.py --set results/eval_sets/val_v1.npz --n 200
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from collections import Counter

import numpy as np


def _load_behavior():
    try:
        from ai_phantom import behavior  # noqa: F401
        return behavior
    except Exception:  # p. ej. sin torch en este equipo
        root = os.path.join(os.path.dirname(__file__), "..", "ai_phantom", "behavior")
        spec = importlib.util.spec_from_file_location(
            "behavior_pkg", os.path.join(root, "__init__.py"),
            submodule_search_locations=[root])
        mod = importlib.util.module_from_spec(spec)
        sys.modules["behavior_pkg"] = mod
        spec.loader.exec_module(mod)
        return mod


B = _load_behavior()


def run_episode(walls, ghost0, rng, *, omniscient=False, max_ticks=256, brain_cfg=None, player_cfg=None, pilot=None):
    player = B.spawn_far_hidden(walls, ghost0, rng)
    evader = B.ScriptedEvader(walls, rng, player_cfg)
    brain = B.GhostBrain(walls, rng, brain_cfg)
    ghost, acc = ghost0, 0.0
    if pilot is not None:
        pilot.env.load_case(walls, ghost0, player)

    def move(target, st):
        if pilot is None:
            return B.greedy_step(walls, ghost, target, rng)
        if target is None or target == ghost:
            return ghost
        pilot.env.step(pilot.act(target, deterministic=(st in ("chase", "alert"))))
        return tuple(int(x) for x in pilot.env.agent)
    states, hist, seen_ticks, first_seen = Counter(), [], 0, None
    losses, prev_st = 0, None
    for t in range(max_ticks):
        if omniscient:
            target, mult, pause, st = player, 1.0, False, "chase"
        else:
            out = brain.update(ghost, player, evader.noise, t)
            target, mult, pause, st = out.target, out.speed_mult, out.pause, out.state.value
        states[st] += 1
        if prev_st in ("chase", "alert") and st == "search":
            losses += 1
        prev_st = st
        if st == "chase":
            seen_ticks += 1
            first_seen = t if first_seen is None else first_seen
        ghost_t0, acc = ghost, acc + (0.0 if pause else mult)
        while acc >= 1.0:
            acc -= 1.0
            ghost = move(target, st)
            hist.append(ghost)
            if ghost == player:
                return dict(caught=True, t=t, states=states, osc=_osc(hist), seen=seen_ticks, first=first_seen, losses=losses)
            if not omniscient and ghost == target:
                break
        prev_p = player
        player = evader.step(player, ghost, t)
        if player == ghost or (player == ghost_t0 and ghost == prev_p):  # cruce
            return dict(caught=True, t=t, states=states, osc=_osc(hist), seen=seen_ticks, first=first_seen, losses=losses)
    return dict(caught=False, t=max_ticks, states=states, osc=_osc(hist), seen=seen_ticks, first=first_seen, losses=losses)


def _osc(hist):
    return sum(1 for i in range(2, len(hist)) if hist[i] == hist[i - 2] and hist[i] != hist[i - 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="results/eval_sets/val_v1.npz")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default=None, help="checkpoint .pt: usa la política RL como piloto (si no, BFS voraz)")
    a = ap.parse_args()
    d = np.load(a.set, allow_pickle=True)
    n = min(a.n, len(d["walls"]))
    pilot = None
    if a.ckpt:
        import torch
        from ai_phantom.behavior.pilot import RLPilot, load_policy
        from ai_phantom.envs.maze.maze_env import MazeEnv
        policy, mcfg, _ = load_policy(a.ckpt)
        pilot = RLPilot(policy, MazeEnv(mcfg, seed=0))
    for label, omni in (("omnisciente (hoy)", True), ("percepción parcial", False)):
        rng = np.random.default_rng(a.seed)
        rs = [run_episode(d["walls"][i].astype(bool), tuple(int(x) for x in d["agents"][i]), rng, omniscient=omni, pilot=pilot)
              for i in range(n)]
        cap = np.mean([r["caught"] for r in rs])
        ts = [r["t"] for r in rs if r["caught"]] or [0]
        tt, med, p90 = np.mean(ts), np.median(ts), np.percentile(ts, 90)
        tot = sum(sum(r["states"].values()) for r in rs)
        mix = {k: round(sum(r["states"][k] for r in rs) / tot, 2) for k in ("patrol", "investigate", "alert", "chase", "search")}
        seen = np.mean([r["seen"] > 0 for r in rs])
        lost = np.mean([r["losses"] for r in rs])
        print(f"{label:20s} captura={cap:.2f} t_medio={tt:.0f} mediana={med:.0f} p90={p90:.0f} osc/ep={np.mean([r['osc'] for r in rs]):.1f} "
              f"lo_ve_alguna_vez={seen:.2f} pierde_de_vista/ep={lost:.2f} eps_con_busqueda={np.mean([r['losses']>0 for r in rs]):.2f} estados={mix}")


if __name__ == "__main__":
    main()
