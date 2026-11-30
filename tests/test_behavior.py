"""Pruebas de ai_phantom.behavior (solo numpy). Ejecutar: python tests/test_behavior.py"""
import importlib.util
import os
import sys

import numpy as np

_root = os.path.join(os.path.dirname(__file__), "..", "ai_phantom", "behavior")
_spec = importlib.util.spec_from_file_location("behavior_pkg", os.path.join(_root, "__init__.py"),
                                               submodule_search_locations=[_root])
B = importlib.util.module_from_spec(_spec)
sys.modules["behavior_pkg"] = B
_spec.loader.exec_module(B)


def corridor():
    w = np.ones((7, 7), dtype=bool)
    w[1, 1:6] = False   # pasillo superior
    w[1:6, 5] = False   # baja por la derecha
    w[5, 1:6] = False   # pasillo inferior
    return w


def test_los_blocked_by_wall():
    w = corridor()
    assert B.line_of_sight(w, (1, 1), (1, 5))
    assert not B.line_of_sight(w, (1, 1), (5, 1))
    assert not B.line_of_sight(w, (1, 3), (5, 3))


def test_stamina_drains_and_exhausts():
    s = B.Stamina()
    for _ in range(200):
        s.tick(True, True)
    assert s.exhausted and s.energy < 0.3
    speed, _ = s.tick(True, True)
    assert speed == s.cfg.walk_speed          # agotado: no puede correr
    for _ in range(100):
        s.tick(False, False)
    assert not s.exhausted and s.energy > 0.9


def test_spawn_far_and_hidden():
    w = corridor()
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = B.spawn_far_hidden(w, (1, 1), rng)
        assert not w[p] and p != (1, 1)
        assert B.bfs_dist(w, (1, 1))[p] >= 8


def test_brain_state_flow():
    w = corridor()
    rng = np.random.default_rng(1)
    brain = B.GhostBrain(w, rng)
    st = [brain.update((1, 1), (5, 1), 0.0, t).state for t in range(3)]
    assert all(s == B.GhostState.PATROL for s in st)       # no lo ve: patrulla
    seen = [brain.update((1, 1), (1, 4), 0.0, 10 + t).state for t in range(8)]
    assert B.GhostState.ALERT in seen and seen[-1] == B.GhostState.CHASE
    out = brain.update((1, 1), (5, 1), 0.0, 30)             # lo pierde de vista
    assert out.state == B.GhostState.SEARCH and out.target is not None


def test_brain_hears_sprint():
    w = corridor()
    brain = B.GhostBrain(w, np.random.default_rng(2))
    out = brain.update((1, 1), (5, 1), 6.0, 0)              # tras la pared, corriendo
    assert out.state == B.GhostState.INVESTIGATE


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
