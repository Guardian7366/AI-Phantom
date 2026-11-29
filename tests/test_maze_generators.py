# tests/test_maze_generators.py
# python -m pytest tests/test_maze_generators.py -q
import numpy as np
import pytest

from ai_phantom.envs.maze import MazeConfig, MazeEnv
from ai_phantom.envs.maze.curriculum import DEFAULT_MAZE_CURRICULUM, apply_stage
from ai_phantom.envs.maze.generators import MAZE_GENERATORS, generate_maze, maze_stats
from ai_phantom.envs.maze.maze_utils import bfs_distance_map


def _single_component(walls: np.ndarray) -> bool:
    free = np.argwhere(~walls)
    dm = bfs_distance_map(walls, (int(free[0, 0]), int(free[0, 1])))
    return int((dm >= 0).sum()) == len(free)


@pytest.mark.parametrize("kind", MAZE_GENERATORS)
@pytest.mark.parametrize("braid,rooms", [(0.0, 0), (0.5, 1), (1.0, 2)])
def test_connected_and_reproducible(kind, braid, rooms):
    for seed in range(40):
        a = generate_maze(kind, np.random.default_rng(seed), 12, 12, braid=braid, rooms=rooms, record=True)
        b = generate_maze(kind, np.random.default_rng(seed), 12, 12, braid=braid, rooms=rooms, record=True)
        assert a.walls.shape == (12, 12) and a.walls.dtype == bool
        assert np.array_equal(a.walls, b.walls)
        assert _single_component(a.walls)
        # el orden de tallado cubre exactamente las celdas libres
        assert len(a.carve_order) == int((~a.walls).sum())
        assert len(set(a.carve_order)) == len(a.carve_order)


def test_perfect_maze_is_a_maze():
    st = [maze_stats(generate_maze("backtracker", np.random.default_rng(s), 12, 12, spare_open=0.0).walls)
          for s in range(100)]
    assert np.mean([s["corridor_frac"] for s in st]) > 0.8
    assert max(s["open_2x2"] for s in st) == 0


def test_braid_removes_dead_ends():
    def dead(b):
        return np.mean([maze_stats(generate_maze("backtracker", np.random.default_rng(s), 12, 12,
                                                 braid=b, spare_open=0.0).walls)["dead_ends"] for s in range(100)])
    assert dead(1.0) < dead(0.5) < dead(0.0)


def test_spare_strip_not_always_on_same_side():
    sides = set()
    for s in range(60):
        w = generate_maze("prim", np.random.default_rng(s), 12, 12, spare_open=0.0).walls
        sides.add((bool(w[0].all()), bool(w[-1].all()), bool(w[:, 0].all()), bool(w[:, -1].all())))
    assert len(sides) > 1


def test_noise_default_unchanged():
    """El generador por defecto sigue siendo el ruido original (sets *_v1 intactos)."""
    cfg = MazeConfig(height=12, width=12, use_walls=True, wall_prob=0.18, max_steps=256, min_manhattan=6)
    assert cfg.maze_generator == "noise"
    env = MazeEnv(cfg, seed=0)
    d = np.load("results/eval_sets/val_v1.npz")
    for i in range(50):
        env.rebuild_walls(seed=5_000_000 + i, wall_prob=0.18)
        env.reset(seed=6_000_000 + i, phase=1)
        assert np.array_equal(env.walls, d["walls"][i])
        assert tuple(env.agent) == tuple(d["agents"][i]) and tuple(env.goal) == tuple(d["goals"][i])


@pytest.mark.parametrize("stage", DEFAULT_MAZE_CURRICULUM, ids=lambda s: s.name)
def test_env_with_curriculum_stage(stage):
    cfg = MazeConfig(height=12, width=12, use_walls=True, max_steps=256)
    apply_stage(cfg, stage)
    env = MazeEnv(cfg, seed=0)
    for i in range(20):
        env.rebuild_walls(seed=100 + i)
        obs, _ = env.reset(seed=200 + i, phase=1)
        assert obs.shape[1:] == (12, 12)
        assert env._dist_map[env.agent] > 0
