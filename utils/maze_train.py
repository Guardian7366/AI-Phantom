# utils/maze_train.py
"""
Pantalla TRAINING.

Entrena el fantasma v2 (red convolucional recurrente sin canal BFS) con DAgger y el
currículo de laberintos procedurales, EN VIVO desde la interfaz:

  - El entrenador (ai_phantom/training/dagger_v2.py) corre en un hilo aparte; es el mismo
    código que scripts/train_v2.py.
  - A la izquierda se ve una partida de demostración (utils/training_showcase.py): el
    fantasma, con el modelo más reciente, persigue a la persona en laberintos del mismo
    tipo que usa el currículo. Usa los sprites HD y el autotiling del juego.
  - A la derecha, el estado del entrenamiento: tiempo, ronda, etapa del currículo, pérdida,
    acierto frente al maestro BFS, validación en los conjuntos congelados y checkpoint.

El checkpoint (results/checkpoints/v2/ghost_v2_nobfs.pt, el que carga el juego) SOLO se
sobrescribe si el entrenamiento supera al actual en los conjuntos de validación.
RESTART guarda antes una copia en results/checkpoints/v2/backup/ y entrena desde cero.

La percepción parcial y la energía del jugador (ai_phantom/behavior) no se entrenan: son un
cerebro con reglas que decide A DÓNDE ir; esta red aprende CÓMO llegar. Por eso aquí el
objetivo es la posición real de la persona.
"""
from __future__ import annotations

import os
import shutil
import threading
import time
from typing import List, Optional, Tuple

import pygame

from ai_phantom.training import DaggerConfig, DaggerTrainer, TrainStatus
from utils.conf import FPS, V2_BACKUP_DIR, V2_CKPT, WINDOW_WIDTH, Config
from utils.maze_visuals import MazeVisuals
from utils.start_menu import Button, Icon_Button, SettingsPanel
from utils.training_showcase import TrainingShowcase

# Minutos de entrenamiento ACTIVO por sesión (la pausa no cuenta). Ajustable sin tocar código.
SESSION_MINUTES = float(os.environ.get("AI_PHANTOM_TRAIN_MINUTES", "10"))

# Hilo de la sesión anterior (si el jugador sale y vuelve a entrar mientras aún cierra)
_PREV_THREAD: Optional[threading.Thread] = None

PHASE_TEXT = {
    "init": "PREPARING ENVIRONMENTS",
    "baseline": "MEASURING THE CURRENT CHECKPOINT",
    "collect": "COLLECTING: THE GHOST DRIVES, BFS TEACHES",
    "train": "LEARNING FROM THE BFS LABELS",
    "validate": "VALIDATING ON FROZEN MAZES",
    "done": "SESSION FINISHED",
    "error": "TRAINING ERROR",
}
PHASE_SHORT = {
    "init": "PREPARING", "baseline": "BASELINE", "collect": "COLLECT", "train": "LEARN",
    "validate": "VALIDATE", "done": "DONE", "error": "ERROR",
}


def restart_training() -> Optional[str]:
    """
    RESTART: el checkpoint v2 actual se mueve a results/checkpoints/v2/backup/ (con fecha)
    y la sesión siguiente entrena desde cero. Devuelve la ruta del respaldo.
    """
    if not os.path.exists(V2_CKPT):
        return None
    os.makedirs(V2_BACKUP_DIR, exist_ok=True)
    stem = os.path.splitext(os.path.basename(V2_CKPT))[0]
    dst = os.path.join(V2_BACKUP_DIR, f"{stem}_{time.strftime('%Y%m%d_%H%M%S')}.pt")
    shutil.move(V2_CKPT, dst)
    return dst


def build_trainer_config(*, minutes: Optional[float] = None, **overrides) -> DaggerConfig:
    """
    Configuración de una sesión desde la interfaz.
    - Si existe el checkpoint v2: se CONTINÚA desde él (maestro con poca prob., lr bajo,
      currículo desde los laberintos) y solo se guarda si mejora (guard).
    - Si no existe: desde cero con el currículo completo.
    """
    cont = os.path.exists(V2_CKPT)
    kw = dict(
        out=V2_CKPT,
        init=V2_CKPT if cont else None,
        minutes=SESSION_MINUTES if minutes is None else minutes,
        lr=7e-4 if cont else 2e-3,
        beta_start=0.25 if cont else 1.0,
        beta_rounds=8,
        n_envs=64,
        steps_per_round=32,
        updates_per_round=30,
        eval_every=6,
        eval_strict=False,
        curriculum=True,
        curriculum_start=2 if cont else 0,
        val_sets=("val_v1", "val_maze_v1"),
        # Desde cero el modelo apenas anda y validar 1200 casos tarda minutos: 300 por set basta para elegir BEST
        val_cases=None if cont else 300,
        guard=cont,
        verbose=False,
    )
    kw.update(overrides)
    return DaggerConfig(**kw)


def _fmt_time(minutes: float) -> str:
    s = int(max(0.0, minutes) * 60)
    return f"{s // 60:02d}:{s % 60:02d}"


class MazeTrainingScreen:
    """Pantalla de entrenamiento del fantasma v2 (UI)."""

    # Ajustes que pisan a build_trainer_config (las pruebas los usan para sesiones cortas)
    trainer_overrides: dict = {}

    def __init__(self, config: Config, show_start_popup: bool = True):
        self.clock = config.clock
        self.settings = config.settings
        self.screen = config.screen
        self.click_sound = config.click_sound
        self.font_title = config.font_title
        self.font_statsTitle = config.font_statsTitle
        self.font_button = config.font_button
        self.font_text = config.font_text

        self.running = True
        self.show_settings = False

        # Estado de la sesión
        self.trainer: Optional[DaggerTrainer] = None
        self.thread: Optional[threading.Thread] = None
        self.showcase: Optional[TrainingShowcase] = None
        self.status = TrainStatus(total_minutes=SESSION_MINUTES)
        self._status_tick = 0
        self.playing = False        # False = en pausa o aún sin empezar
        self.started = False
        self._launch_pending = False
        self.finishing = False      # el jugador pidió FINISH: se está validando
        self.ended = False
        self.speed_index = 0
        self.speeds = [1, 2, 4, 10]
        self.step_ms_list = [220, 110, 55, 22]   # ms por paso del fantasma en la demostración
        self.continuing = os.path.exists(V2_CKPT)

        # Sprites HD + render (los mismos del juego)
        self.visuals = MazeVisuals()

        self._create_buttons()
        self.start_popup_rect: Optional[pygame.Rect] = None
        self.end_popup_rect: Optional[pygame.Rect] = None
        self._recalc_layout()

        self.settings.apply_music_volume()
        self.settings.apply_sfx_volume(self.click_sound)
        self.settings_panel = SettingsPanel(self.screen, self.settings, self.click_sound, self.font_button)

        if show_start_popup:
            self._create_start_popup()
        else:
            self.start_training()

    # ----------------------
    # SESSION
    # ----------------------
    def start_training(self) -> None:
        self.start_popup_rect = None
        self.started = True
        self.playing = True
        self._launch_pending = True
        self._try_launch()

    def _try_launch(self) -> None:
        """
        Crea el entrenador y su hilo. Si una sesión anterior todavía termina de validar, espera:
        la configuración se arma DESPUÉS, para ver el checkpoint que esa sesión haya guardado
        (continuar desde él, con guard) y no pisarlo.
        """
        global _PREV_THREAD
        if not self._launch_pending:
            return
        if _PREV_THREAD is not None and _PREV_THREAD.is_alive():
            return
        self._launch_pending = False
        self.continuing = os.path.exists(V2_CKPT)
        self.trainer = DaggerTrainer(build_trainer_config(**self.trainer_overrides))
        self.showcase = TrainingShowcase(self.trainer, self.visuals)
        self.thread = threading.Thread(target=self.trainer.run, name="ghost-trainer", daemon=True)
        _PREV_THREAD = self.thread
        self.thread.start()

    def _stop_trainer(self, final_eval: bool) -> None:
        if self.trainer is not None and self.thread is not None and self.thread.is_alive():
            self.trainer.set_paused(False)
            self.trainer.request_stop(final_eval=final_eval)

    def _poll_status(self) -> None:
        if self.trainer is None:
            return
        now = pygame.time.get_ticks()
        if now - self._status_tick < 120:
            return
        self._status_tick = now
        self.status = self.trainer.status_snapshot()
        if self.status.finished and not self.ended:
            self.ended = True
            self.playing = False
            self._create_end_popup()

    # ----------------------
    # CREATION & LAYOUT
    # ----------------------
    def _create_buttons(self):
        self.btn_back = Icon_Button((20, 20, 70, 70), "assets/images/back.png", self.font_button, (60, 60, 90), (90, 90, 140), click_sound=self.click_sound)
        self.btn_settings = Icon_Button((WINDOW_WIDTH - 160, 20, 75, 75), "assets/images/gear.png", self.font_button, (40, 40, 60), (80, 80, 120), click_sound=self.click_sound)
        self.btn_play = Button((0, 0, 170, 44), "PAUSE", self.font_button, (40, 120, 40), (60, 160, 60), click_sound=self.click_sound)
        self.btn_ff = Button((0, 0, 110, 44), "x1", self.font_button, (60, 60, 90), (100, 100, 140), click_sound=self.click_sound)
        self.btn_finish = Button((0, 0, 190, 44), "FINISH", self.font_button, (150, 80, 40), (190, 110, 60), click_sound=self.click_sound)

    def _create_start_popup(self):
        width, height = self.screen.get_size()
        self.start_popup_rect = pygame.Rect(int(width * 0.08), int(height * 0.22), int(width * 0.84), int(height * 0.54))
        r = self.start_popup_rect
        label = "CONTINUE" if self.continuing else "START"
        self.btn_start = Button((0, 0, 240, 50), label, self.font_button, (60, 132, 194), (95, 154, 206), click_sound=self.click_sound)
        self.btn_start.rect.center = (r.centerx + r.width // 4, r.bottom - 42)
        self.btn_restart = Button((0, 0, 220, 50), "RESTART", self.font_button, (60, 132, 194), (95, 154, 206), click_sound=self.click_sound)
        self.btn_restart.rect.center = (r.centerx - r.width // 4, r.bottom - 42)

    def _create_end_popup(self):
        width, height = self.screen.get_size()
        self.end_popup_rect = pygame.Rect(int(width * 0.08), int(height * 0.28), int(width * 0.84), int(height * 0.40))
        r = self.end_popup_rect
        err = self.status.phase == "error"
        self.btn_continue = Button((0, 0, 240, 50), "CONTINUE", self.font_button, (60, 132, 194), (95, 154, 206), click_sound=self.click_sound)
        self.btn_exit = Button((0, 0, 180, 50), "EXIT", self.font_button, (60, 60, 90), (90, 90, 140), click_sound=self.click_sound)
        if err:
            self.btn_exit.rect.center = (r.centerx, r.bottom - 50)
        else:
            self.btn_continue.rect.center = (r.centerx - r.width // 4, r.bottom - 50)
            self.btn_exit.rect.center = (r.centerx + r.width // 4, r.bottom - 50)

    def _recalc_layout(self):
        width, height = self.screen.get_size()
        gap = 18
        margin = 30

        self.title_pos = (width // 2, 48)
        self.banner_rect = pygame.Rect(0, 105, width, 40)

        area_top = self.banner_rect.bottom + 10
        bar_h = 44
        area_h = max(100, height - area_top - bar_h - 28)

        total_w = width - 2 * margin
        stats_w = max(270, int(total_w * 0.36))
        maze_w = total_w - stats_w - gap

        self.maze_rect = pygame.Rect(margin, area_top, maze_w, area_h)
        self.stats_rect = pygame.Rect(margin + maze_w + gap, area_top, stats_w, area_h)

        bar_y = self.maze_rect.bottom + 12
        self.btn_play.rect.topleft = (self.maze_rect.left, bar_y)
        self.btn_ff.rect.topleft = (self.btn_play.rect.right + 12, bar_y)
        self.btn_finish.rect.topleft = (self.btn_ff.rect.right + 12, bar_y)

        self.btn_back.rect.topleft = (20, 20)
        self.btn_back.rect.size = (75, 75)
        self.btn_settings.rect.topright = (width - 20, 20)
        self.btn_settings.rect.size = (75, 75)

        rows = int(self.showcase.env.cfg.height) if self.showcase else 12
        cols = int(self.showcase.env.cfg.width) if self.showcase else 12
        self.grid_rect, self.cell_px, self.border_px = MazeVisuals.layout(self.maze_rect.inflate(-12, -12), rows, cols)

    # ----------------------
    # TEXT HELPERS
    # ----------------------
    @staticmethod
    def _fit(text: str, font: pygame.font.Font, color, max_w: int) -> pygame.Surface:
        """Texto que cabe en max_w: reduce hasta 70 % y, si aún no cabe, recorta con '...'."""
        surf = font.render(text, False, color)
        w = surf.get_width()
        if w <= max_w or max_w <= 0:
            return surf
        scale = max(0.70, max_w / float(w))
        surf = pygame.transform.scale(surf, (max(1, int(w * scale)), max(1, int(surf.get_height() * scale))))
        if surf.get_width() <= max_w:
            return surf
        s = text
        while len(s) > 3 and font.size(s + "...")[0] * scale > max_w:
            s = s[:-1]
        base = font.render(s + "...", False, color)
        return pygame.transform.scale(base, (max(1, int(base.get_width() * scale)), max(1, int(base.get_height() * scale))))

    # ----------------------
    # DRAW
    # ----------------------
    def _draw_title(self):
        title = self.font_title.render("TRAINING", False, (255, 255, 255))
        self.screen.blit(title, title.get_rect(center=self.title_pos))

    def _banner_message(self) -> str:
        st = self.status
        if not self.started:
            return "GHOST V2: RECURRENT NET + DAGGER  |  PROCEDURAL MAZE CURRICULUM"
        if self._launch_pending:
            return "WAITING FOR THE PREVIOUS SESSION TO FINISH VALIDATING..."
        if self.trainer is not None and self.trainer.paused and not st.finished:
            return "PAUSED  |  PRESS PLAY TO RESUME"
        if self.finishing and not st.finished:
            return "FINISHING: VALIDATING BEFORE SAVING..."
        msg = PHASE_TEXT.get(st.phase, st.phase.upper())
        if st.phase in ("collect", "train") and st.stage_index >= 0:
            msg += f"  |  MAZES: {st.stage_name.upper()}"
        return msg

    def _draw_banner(self) -> None:
        pygame.draw.rect(self.screen, (14, 16, 26), self.banner_rect)
        pygame.draw.line(self.screen, (80, 80, 90), (0, self.banner_rect.top), (self.banner_rect.width, self.banner_rect.top), 2)
        pygame.draw.line(self.screen, (50, 50, 60), (0, self.banner_rect.bottom), (self.banner_rect.width, self.banner_rect.bottom), 2)
        surf = self._fit(self._banner_message(), self.font_text, (235, 235, 235), self.banner_rect.width - 52)
        self.screen.blit(surf, (26, self.banner_rect.centery - surf.get_height() // 2))

    def _draw_maze_area(self):
        pygame.draw.rect(self.screen, (12, 14, 22), self.maze_rect)
        pygame.draw.rect(self.screen, (90, 90, 90), self.maze_rect, 3)
        pygame.draw.rect(self.screen, (150, 150, 150), self.maze_rect, 2)
        if self.showcase is None or self.showcase.state == "idle":
            msg = self.font_text.render("WAITING FOR THE FIRST MAZE...", False, (170, 170, 180))
            self.screen.blit(msg, msg.get_rect(center=self.maze_rect.center))
            return
        self.visuals.draw(self.screen, self.grid_rect, self.cell_px, self.border_px,
                          state="running" if self.showcase.state == "running" else "done")

        # Etiqueta de la demostración sobre el laberinto
        sc = self.showcase
        tag = f"DEMO #{sc.episodes}  {sc.stage_name.upper()}"
        if sc.state == "caught":
            tag += "  CAUGHT"
        elif sc.state == "lost":
            tag += "  LOST"
        surf = self._fit(tag, self.font_text, (225, 225, 235), self.maze_rect.width - 20)
        self.screen.blit(surf, (self.maze_rect.left + 10, self.maze_rect.top + 6))

    def _draw_bar(self, x: int, y: int, w: int, frac: float, color, h: int = 10) -> None:
        bar = pygame.Rect(x, y, w, h)
        pygame.draw.rect(self.screen, (40, 44, 58), bar)
        fill = bar.copy()
        fill.width = int(bar.width * max(0.0, min(1.0, frac)))
        pygame.draw.rect(self.screen, color, fill)
        pygame.draw.rect(self.screen, (120, 120, 130), bar, 1)

    def _draw_sparkline(self, x: int, y: int, w: int, h: int, values: List[float], color) -> None:
        box = pygame.Rect(x, y, w, h)
        pygame.draw.rect(self.screen, (20, 22, 32), box)
        pygame.draw.rect(self.screen, (70, 70, 80), box, 1)
        if len(values) < 2:
            return
        lo, hi = min(values), max(values)
        span = max(1e-6, hi - lo)
        n = len(values)
        pts = [(x + 3 + (w - 6) * i / (n - 1), y + h - 3 - (h - 6) * (v - lo) / span) for i, v in enumerate(values)]
        pygame.draw.lines(self.screen, color, False, pts, 2)

    def _draw_stats_area(self) -> None:
        pygame.draw.rect(self.screen, (12, 14, 22), self.stats_rect)
        pygame.draw.rect(self.screen, (90, 90, 90), self.stats_rect, 3)

        st = self.status
        r = self.stats_rect
        x = r.left + 14
        y = r.top + 10
        max_y = r.bottom - 8
        max_w = r.width - 28
        white, grey, teal, amber = (235, 235, 235), (170, 170, 182), (90, 210, 190), (230, 170, 70)

        def big(text, color=white):
            nonlocal y
            surf = self._fit(text, self.font_button, color, max_w)
            self.screen.blit(surf, (x, y))
            y += surf.get_height() + 4

        def line(text, color=white, gap=3):
            nonlocal y
            if y > max_y - 16:
                return
            surf = self._fit(text, self.font_text, color, max_w)
            self.screen.blit(surf, (x, y))
            y += surf.get_height() + gap

        def sep():
            nonlocal y
            y += 3
            pygame.draw.line(self.screen, (70, 70, 80), (x, y), (r.right - 14, y), 2)
            y += 7

        phase = "PAUSED" if (self.trainer is not None and self.trainer.paused and not st.finished) else PHASE_SHORT.get(st.phase, st.phase.upper())
        big(phase, amber if st.phase in ("validate", "baseline") else teal)

        # Tiempo activo de la sesión
        active = st.phase in ("collect", "train", "validate", "done")
        elapsed = self.trainer.elapsed_minutes() if (self.trainer is not None and active and not st.finished) else st.minutes
        line(f"TIME {_fmt_time(elapsed)} / {_fmt_time(st.total_minutes)}", white, 4)
        self._draw_bar(x, y, max_w, elapsed / max(1e-9, st.total_minutes), (90, 150, 230))
        y += 18
        line(f"ROUND {st.round}   UPDATES {st.updates}", grey)

        # Currículo de laberintos
        if st.stage_index >= 0 and st.n_stages > 0:
            line(f"MAZES {st.stage_index + 1}/{st.n_stages}: {st.stage_name.upper()}", white, 4)
            seg_w = (max_w - 4 * (st.n_stages - 1)) / st.n_stages
            for i in range(st.n_stages):
                seg = pygame.Rect(int(x + i * (seg_w + 4)), y, int(seg_w), 8)
                col = (90, 210, 190) if i < st.stage_index else (240, 200, 90) if i == st.stage_index else (45, 48, 62)
                pygame.draw.rect(self.screen, col, seg)
            y += 16

        sep()
        line(f"LOSS {st.pi_loss:.4f}  MATCH {st.train_acc * 100:4.1f}%", white, 4)
        if y + 38 < max_y:
            self._draw_sparkline(x, y, max_w, 32, [h["acc"] for h in st.history][-40:], teal)
            y += 38

        sep()
        if st.val:
            for name, sr in st.val.items():
                line(f"{name.upper()}: {sr:.3f}", white, 2)
        else:
            line("VAL: PENDING", grey, 2)
        if st.best_mean >= 0:
            line(f"BEST {st.best_mean:.3f}" + (f"  (START {st.baseline_mean:.3f})" if st.baseline_mean >= 0 else ""), teal, 3)

        sep()
        if st.saved:
            line(f"CKPT SAVED x{st.save_count}", teal)
        elif st.finished:
            line("CKPT KEPT: NO IMPROVEMENT", amber)
        else:
            line("CKPT KEPT UNLESS IT IMPROVES" if self.continuing else "CKPT SAVED WHEN VALIDATED", grey)

        if self.showcase is not None:
            sc = self.showcase
            total = max(1, sc.caught + sc.lost)
            line(f"DEMO CAUGHT {sc.caught}/{sc.caught + sc.lost} ({100 * sc.caught / total:.0f}%)", white)

    def _draw_controls(self):
        mouse_pos = pygame.mouse.get_pos()
        for b in (self.btn_back, self.btn_settings):
            b.update(mouse_pos)
            b.draw(self.screen)

        if not self.started or self.ended or self.finishing:
            return
        self.btn_play.text = "PAUSE" if self.playing else "PLAY"
        self.btn_ff.text = f"x{self.speeds[self.speed_index]}"
        for b in (self.btn_play, self.btn_ff, self.btn_finish):
            b.update(mouse_pos)
            b.draw(self.screen)

    def _draw_popup_frame(self, rect: pygame.Rect) -> None:
        shade = pygame.Surface(self.screen.get_size(), pygame.SRCALPHA)
        shade.fill((0, 0, 0, 120))
        self.screen.blit(shade, (0, 0))
        pygame.draw.rect(self.screen, (16, 18, 26), rect)
        pygame.draw.rect(self.screen, (120, 120, 120), rect, 2)

    def _popup_line(self, rect: pygame.Rect, y: int, text: str, color=(200, 200, 210), font=None) -> int:
        font = font or self.font_text
        surf = self._fit(text, font, color, rect.width - 40)
        self.screen.blit(surf, surf.get_rect(midtop=(rect.centerx, y)))
        return y + surf.get_height() + 6

    def _draw_popup_start(self):
        mouse_pos = pygame.mouse.get_pos()
        r = self.start_popup_rect
        self._draw_popup_frame(r)
        y = self._popup_line(r, r.top + 16, "Begin Training?", (255, 255, 255), self.font_button) + 4
        y = self._popup_line(r, y, "GHOST V2: RECURRENT NET, NO BFS CHANNEL, TRAINED WITH DAGGER")
        y = self._popup_line(r, y, "MAZES GET HARDER OVER TIME: NOISE > LOOPS > DEAD ENDS")
        if self.continuing:
            y = self._popup_line(r, y + 6, "CONTINUE improves the current ghost.", (90, 210, 190))
            y = self._popup_line(r, y, "The checkpoint is only replaced if it validates better.", (90, 210, 190))
            self._popup_line(r, y, "RESTART saves a backup and trains from zero.", (230, 170, 70))
        else:
            y = self._popup_line(r, y + 6, "No v2 checkpoint found: training from scratch.", (230, 170, 70))
            self._popup_line(r, y, f"A session lasts about {SESSION_MINUTES:g} minutes (repeat to keep improving).", (200, 200, 210))
        for b in (self.btn_start, self.btn_restart):
            b.update(mouse_pos)
            b.draw(self.screen)

    def _draw_popup_end(self):
        mouse_pos = pygame.mouse.get_pos()
        r = self.end_popup_rect
        st = self.status
        self._draw_popup_frame(r)
        if st.phase == "error":
            y = self._popup_line(r, r.top + 16, "Training Error", (255, 120, 110), self.font_button) + 6
            y = self._popup_line(r, y, st.error or "unknown error", (230, 200, 200))
            self._popup_line(r, y, "The existing checkpoint was not modified.", (200, 200, 210))
        else:
            y = self._popup_line(r, r.top + 16, "Training Finished", (255, 255, 255), self.font_button) + 6
            y = self._popup_line(r, y, f"{st.round} ROUNDS  |  {st.updates} UPDATES  |  {_fmt_time(st.minutes)}")
            if st.val:
                y = self._popup_line(r, y, "  ".join(f"{k.upper()}: {v:.3f}" for k, v in st.val.items()), (235, 235, 235))
            if st.saved:
                self._popup_line(r, y + 4, "NEW CHECKPOINT SAVED", (90, 210, 190))
            else:
                self._popup_line(r, y + 4, "NO IMPROVEMENT: CHECKPOINT KEPT", (230, 170, 70))
        buttons = (self.btn_exit,) if st.phase == "error" else (self.btn_continue, self.btn_exit)
        for b in buttons:
            b.update(mouse_pos)
            b.draw(self.screen)

    # ----------------------
    # INTERACTION
    # ----------------------
    def _handle_control_click(self, event):
        if event.type != pygame.MOUSEBUTTONDOWN:
            return None

        if self.start_popup_rect:
            if self.btn_start.is_clicked(event):
                self.start_training()
                return None
            if self.btn_restart.is_clicked(event):
                restart_training()
                return "maze_train"
            return None

        if self.end_popup_rect:
            if self.btn_exit.is_clicked(event):
                return "selection"
            if self.status.phase != "error" and self.btn_continue.is_clicked(event):
                return "maze_train"
            return None

        if self.btn_back.is_clicked(event):
            self._stop_trainer(final_eval=False)
            return "selection"

        if self.btn_settings.is_clicked(event):
            self.show_settings = True
            return None

        if self.ended or self.finishing or not self.started:
            return None

        if self.btn_play.is_clicked(event):
            if self.status.phase in ("baseline", "validate"):
                return None   # la validación no se puede pausar
            self.playing = not self.playing
            if self.trainer is not None:
                self.trainer.set_paused(not self.playing)
            return None

        if self.btn_ff.is_clicked(event):
            self.speed_index = (self.speed_index + 1) % len(self.speeds)
            return None

        if self.btn_finish.is_clicked(event):
            # termina la sesión: valida lo aprendido y guarda solo si mejora
            self.finishing = True
            self.playing = True
            if self.trainer is not None:
                self.trainer.set_paused(False)
                self.trainer.request_stop(final_eval=True)
        return None

    # ----------------------
    # MAIN LOOP
    # ----------------------
    def run(self):
        while self.running:
            self.clock.tick(FPS)
            self._recalc_layout()
            self._try_launch()
            self._poll_status()

            if self.started and self.playing and self.showcase is not None and not self.ended:
                self.showcase.update(pygame.time.get_ticks(), self.step_ms_list[self.speed_index])

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self._stop_trainer(final_eval=False)
                    pygame.quit()
                    return None

                if self.show_settings:
                    if event.type == pygame.MOUSEBUTTONDOWN:
                        closed = self.settings_panel.handle_settings_click(event)
                        self.screen = pygame.display.get_surface()
                        self.settings_panel.screen = self.screen
                        if closed:
                            self.show_settings = False
                    if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                        self.show_settings = False
                    continue

                res = self._handle_control_click(event)
                if res is not None:
                    return res

                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    self._stop_trainer(final_eval=False)
                    return "selection"

                if event.type == pygame.MOUSEBUTTONDOWN:
                    if (self.maze_rect.collidepoint(event.pos) or self.stats_rect.collidepoint(event.pos)) and self.click_sound:
                        self.click_sound.play()

            self.screen.fill((10, 12, 18))
            self._draw_title()
            self._draw_banner()
            self._draw_maze_area()
            self._draw_stats_area()
            self._draw_controls()

            if self.start_popup_rect:
                self._draw_popup_start()
            if self.end_popup_rect:
                self._draw_popup_end()

            if self.show_settings:
                overlay = pygame.Surface(self.screen.get_size(), pygame.SRCALPHA)
                overlay.fill((0, 0, 0, 150))
                self.screen.blit(overlay, (0, 0))
                self.settings_panel.draw_settings_panel()

            pygame.display.flip()

        return None
