import os

import pygame

from utils.settings_state import SettingsState

# ============================================================
# BASIC CONFIGURATION
# ============================================================

#Screen dimensions
WINDOW_WIDTH = 960
WINDOW_HEIGHT = 640
FPS = 60

#File paths set into variables to retrieve assets
ASSETS_PATH = "assets"
SOUNDS_PATH = os.path.join(ASSETS_PATH, "sounds")
IMAGES_PATH = os.path.join(ASSETS_PATH, "images")
FONTS_PATH = os.path.join(ASSETS_PATH, "fonts")

# Checkpoint del fantasma v2 (el que usa el juego primero y el que entrena la pantalla TRAINING)
V2_CKPT = "results/checkpoints/v2/ghost_v2_nobfs.pt"
V2_BACKUP_DIR = "results/checkpoints/v2/backup"   # RESTART guarda aquí el checkpoint anterior (no se versiona)

# Checkpoints del pipeline v1 (siguen siendo válidos para el juego si no existe el v2)
PHASE_0 = "results/checkpoints/best_phase0.pt"
PHASE_BC = "results/checkpoints/bc_phase1.pt"
PHASE_1 = "results/checkpoints/best_phase1.pt"
FINAL_1 = "results/checkpoints/final_phase1.pt"

# ============================================================

class Config:
    def __init__(self, screen=None, fullscreen=False):
        self.settings = SettingsState()
        self.clock = pygame.time.Clock()

        if fullscreen != None:
            self.settings.fullscreen = fullscreen
        else:
            self.settings.fullscreen = False

        if screen != None:
            self.screen = screen
        else:
            self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT)) # Define default screen mode and size

        pygame.display.set_caption("AI Phantom")

        retro_font_path = os.path.join(FONTS_PATH, "RetroGaming.ttf")

        self.font_title = pygame.font.Font(retro_font_path, 100)
        self.font_statsTitle = pygame.font.Font(retro_font_path, 72)
        self.font_button = pygame.font.Font(retro_font_path, 36)
        self.font_text = pygame.font.Font(retro_font_path, 20)

        pygame.mixer.init()

        click_path = os.path.join(SOUNDS_PATH, "ButtonClick.mp3")
        if os.path.exists(click_path):
            self.click_sound = pygame.mixer.Sound(click_path)
            self.settings.apply_sfx_volume(self.click_sound)
        else:
            self.click_sound = None

        caught_path = os.path.join(SOUNDS_PATH, "Caught.mp3")
        if os.path.exists(caught_path):
            self.caught_sound = pygame.mixer.Sound(caught_path)
            self.settings.apply_sfx_volume(self.click_sound)
        else:
            self.caught_sound = None

    def play_menu_music(self):
        menu_music_path = os.path.join(SOUNDS_PATH, "MenuTheme.mp3")
        if os.path.exists(menu_music_path):
            pygame.mixer.music.stop()
            pygame.mixer.music.load(menu_music_path)
            self.settings.apply_music_volume()
            pygame.mixer.music.play(-1)

    def play_maze_music(self):
        maze_theme_path = os.path.join(SOUNDS_PATH, "MazeSoundtrack.mp3")
        if os.path.exists(maze_theme_path):
            pygame.mixer.music.stop()
            pygame.mixer.music.load(maze_theme_path)
            self.settings.apply_music_volume()
            pygame.mixer.music.play(-1)
