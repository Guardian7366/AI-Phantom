"""Humo del juego sin pantalla (SDL dummy). Necesita pygame, torch y un checkpoint.
Ejecutar desde la raíz:  PYTHONPATH=. python tests/test_game_smoke.py
"""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")


def main():
    import pygame
    pygame.init()
    from utils.conf import Config
    from utils.maze_game import MazeGameScreen
    from ai_phantom.behavior import bfs_dist

    g = MazeGameScreen(Config())
    assert g.placement_mode == "auto" and g.state == "running"
    d = bfs_dist(g.maze_env.walls, tuple(g.maze_env.agent))[g.player_pos]
    assert d >= 8, f"el jugador debe aparecer lejos (bfs={d})"

    # El jugador se mueve con WASD y no atraviesa paredes
    g._grace_until = 0
    start = g.player_pos
    for dname in ("up", "down", "left", "right"):
        g._dir_stack = [dname]
        g._player_next_ms = 0
        g._update_player()
        assert g.maze_env.walls[g.player_pos] == False

    # Modo click: vuelve a placing y se coloca con _commit_goal
    g.state = "done"  # M solo reinicia entre episodios
    g._toggle_placement_mode()
    assert g.placement_mode == "click" and g.state == "placing"
    free = [tuple(c) for c in __import__("numpy").argwhere(~g.maze_env.walls)]
    spot = next(c for c in free if g._is_cell_placeable(c)[0])
    g._commit_goal(spot)
    assert g.state == "running" and g.brain is not None

    # Unos cuadros: el fantasma decide y se mueve sin errores
    t0 = pygame.time.get_ticks()
    while g.state == "running" and pygame.time.get_ticks() - t0 < 8000:
        g._update_player()
        g._update_ghost()
        pygame.time.wait(5)
    print("ok estado:", g.state, g.last_episode_result, g._ghost_state.value)


if __name__ == "__main__":
    main()
