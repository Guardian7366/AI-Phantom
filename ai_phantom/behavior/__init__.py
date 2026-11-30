# ai_phantom/behavior: percepción y comportamiento "humano" del fantasma (solo numpy).
from .grid import bfs_dist, free_cells, neighbors
from .perception import line_of_sight, visible_mask
from .ghost_brain import BrainConfig, BrainOutput, GhostBrain, GhostState, greedy_step
from .player_controller import PlayerConfig, ScriptedEvader, Stamina, spawn_far_hidden

__all__ = [
    "bfs_dist", "free_cells", "neighbors", "line_of_sight", "visible_mask",
    "BrainConfig", "BrainOutput", "GhostBrain", "GhostState", "greedy_step",
    "PlayerConfig", "ScriptedEvader", "Stamina", "spawn_far_hidden",
]
