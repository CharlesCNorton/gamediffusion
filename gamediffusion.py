"""gamediffusion — real-time neural style transfer on a chess board.

Renders a chess game with pygame, applies feedforward neural style transfer
(Johnson et al.) at interactive framerates, displays original and styled
side by side. Pretrained style models are downloaded on first run (~28MB).

Requires: torch (CUDA), pygame, python-chess, numpy, Pillow

Controls:
  SPACE  - random move
  A      - toggle auto-play
  UP/DN  - adjust style blend (0.0 = original, 1.0 = full style)
  1-4    - switch style (candy, mosaic, rain princess, udnie)
  R      - reset board
  Q/ESC  - quit
"""

import chess
import pygame
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time
import random
import os
import urllib.request
import zipfile

# ── Config ──────────────────────────────────────────────────────────────────

BOARD_SIZE = 1024
WINDOW_W = BOARD_SIZE * 2
WINDOW_H = BOARD_SIZE
AUTO_PLAY_DELAY = 2.0
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODEL_URL = "https://www.dropbox.com/s/lrvwfehqdcxoza8/saved_models.zip?dl=1"

STYLE_NAMES = {1: "Candy", 2: "Mosaic", 3: "Rain Princess", 4: "Udnie"}
STYLE_FILES = {1: "candy.pth", 2: "mosaic.pth", 3: "rain_princess.pth", 4: "udnie.pth"}


# ── TransformerNet (Johnson et al.) ─────────────────────────────────────────

class ConvLayer(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride):
        super().__init__()
        self.reflection_pad = nn.ReflectionPad2d(kernel_size // 2)
        self.conv2d = nn.Conv2d(in_ch, out_ch, kernel_size, stride)

    def forward(self, x):
        return self.conv2d(self.reflection_pad(x))


class ResidualBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv1 = ConvLayer(ch, ch, 3, 1)
        self.in1 = nn.InstanceNorm2d(ch, affine=True, track_running_stats=True)
        self.conv2 = ConvLayer(ch, ch, 3, 1)
        self.in2 = nn.InstanceNorm2d(ch, affine=True, track_running_stats=True)

    def forward(self, x):
        return x + self.in2(self.conv2(F.relu(self.in1(self.conv1(x)))))


class UpsampleConvLayer(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride, upsample=None):
        super().__init__()
        self.upsample = upsample
        self.reflection_pad = nn.ReflectionPad2d(kernel_size // 2)
        self.conv2d = nn.Conv2d(in_ch, out_ch, kernel_size, stride)

    def forward(self, x):
        if self.upsample:
            x = F.interpolate(x, mode='nearest', scale_factor=self.upsample)
        return self.conv2d(self.reflection_pad(x))


class TransformerNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = ConvLayer(3, 32, 9, 1)
        self.in1 = nn.InstanceNorm2d(32, affine=True, track_running_stats=True)
        self.conv2 = ConvLayer(32, 64, 3, 2)
        self.in2 = nn.InstanceNorm2d(64, affine=True, track_running_stats=True)
        self.conv3 = ConvLayer(64, 128, 3, 2)
        self.in3 = nn.InstanceNorm2d(128, affine=True, track_running_stats=True)
        self.res1 = ResidualBlock(128)
        self.res2 = ResidualBlock(128)
        self.res3 = ResidualBlock(128)
        self.res4 = ResidualBlock(128)
        self.res5 = ResidualBlock(128)
        self.deconv1 = UpsampleConvLayer(128, 64, 3, 1, upsample=2)
        self.in4 = nn.InstanceNorm2d(64, affine=True, track_running_stats=True)
        self.deconv2 = UpsampleConvLayer(64, 32, 3, 1, upsample=2)
        self.in5 = nn.InstanceNorm2d(32, affine=True, track_running_stats=True)
        self.deconv3 = ConvLayer(32, 3, 9, 1)

    def forward(self, x):
        y = F.relu(self.in1(self.conv1(x)))
        y = F.relu(self.in2(self.conv2(y)))
        y = F.relu(self.in3(self.conv3(y)))
        y = self.res1(y)
        y = self.res2(y)
        y = self.res3(y)
        y = self.res4(y)
        y = self.res5(y)
        y = F.relu(self.in4(self.deconv1(y)))
        y = F.relu(self.in5(self.deconv2(y)))
        y = self.deconv3(y)
        return y


# ── Model Loading ───────────────────────────────────────────────────────────

def download_models():
    os.makedirs(MODEL_DIR, exist_ok=True)
    needed = [f for f in STYLE_FILES.values()
              if not os.path.exists(os.path.join(MODEL_DIR, f))]
    if not needed:
        return
    zip_path = os.path.join(MODEL_DIR, "saved_models.zip")
    print("Downloading pretrained style models...", flush=True)
    urllib.request.urlretrieve(MODEL_URL, zip_path)
    with zipfile.ZipFile(zip_path, 'r') as z:
        for member in z.namelist():
            basename = os.path.basename(member)
            if basename in STYLE_FILES.values():
                with z.open(member) as src, \
                     open(os.path.join(MODEL_DIR, basename), 'wb') as dst:
                    dst.write(src.read())
    os.remove(zip_path)
    print("Models ready.", flush=True)


def load_style_model(style_id):
    model = TransformerNet()
    path = os.path.join(MODEL_DIR, STYLE_FILES[style_id])
    state = torch.load(path, map_location='cuda', weights_only=True)
    model.load_state_dict(state)
    model.to('cuda').eval().half()
    return model


# ── Chess Renderer ──────────────────────────────────────────────────────────

class ChessRenderer:
    LIGHT = (240, 217, 181)
    DARK = (181, 136, 99)
    PIECE_CHARS = {
        'K': '\u2654', 'Q': '\u2655', 'R': '\u2656',
        'B': '\u2657', 'N': '\u2658', 'P': '\u2659',
        'k': '\u265A', 'q': '\u265B', 'r': '\u265C',
        'b': '\u265D', 'n': '\u265E', 'p': '\u265F',
    }

    def __init__(self, size=512):
        self.size = size
        self.sq = size // 8
        self.surface = pygame.Surface((size, size))
        for name in ['Segoe UI Symbol', 'Arial Unicode MS', 'DejaVu Sans', None]:
            try:
                self.font = pygame.font.SysFont(name, int(self.sq * 0.75))
                break
            except Exception:
                continue

    def render(self, board):
        for rank in range(8):
            for file in range(8):
                x = file * self.sq
                y = (7 - rank) * self.sq
                color = self.LIGHT if (rank + file) % 2 == 0 else self.DARK
                pygame.draw.rect(self.surface, color, (x, y, self.sq, self.sq))
                piece = board.piece_at(chess.square(file, rank))
                if piece:
                    char = self.PIECE_CHARS[piece.symbol()]
                    fg = (255, 255, 240) if piece.color == chess.WHITE else (25, 25, 25)
                    text = self.font.render(char, True, fg)
                    rect = text.get_rect(center=(x + self.sq // 2, y + self.sq // 2))
                    self.surface.blit(text, rect)
        return self.surface

    def to_tensor(self):
        raw = pygame.image.tobytes(self.surface, 'RGB')
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(self.size, self.size, 3).copy()
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).half().cuda()


# ── Style Transfer ──────────────────────────────────────────────────────────

def stylize(model, input_tensor, alpha=1.0):
    with torch.no_grad():
        styled = model(input_tensor).clamp(0, 255)
    if alpha < 1.0:
        styled = alpha * styled + (1.0 - alpha) * input_tensor
    return styled


def tensor_to_surface(t):
    arr = t.squeeze(0).permute(1, 2, 0).byte().cpu().numpy()
    return pygame.image.frombuffer(arr.tobytes(), (arr.shape[1], arr.shape[0]), 'RGB')


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    pygame.display.set_caption("gamediffusion")
    clock = pygame.time.Clock()

    board = chess.Board()
    renderer = ChessRenderer(BOARD_SIZE)
    download_models()

    current_style = 1
    alpha = 0.8
    auto_play = True
    last_auto_move = time.time()

    print("Loading style model...", flush=True)
    model = load_style_model(current_style)
    dummy = torch.zeros(1, 3, BOARD_SIZE, BOARD_SIZE, dtype=torch.float16, device='cuda')
    with torch.no_grad():
        model(dummy)
    print("Ready.", flush=True)

    hud_font = pygame.font.SysFont(None, 24)
    frame_times = []

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif event.key == pygame.K_SPACE:
                    moves = list(board.legal_moves)
                    if moves:
                        board.push(random.choice(moves))
                elif event.key == pygame.K_a:
                    auto_play = not auto_play
                elif event.key == pygame.K_UP:
                    alpha = min(1.0, round(alpha + 0.05, 2))
                elif event.key == pygame.K_DOWN:
                    alpha = max(0.0, round(alpha - 0.05, 2))
                elif event.key == pygame.K_r:
                    board.reset()
                elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
                    current_style = event.key - pygame.K_0
                    model = load_style_model(current_style)

        if auto_play and time.time() - last_auto_move > AUTO_PLAY_DELAY:
            moves = list(board.legal_moves)
            if moves:
                board.push(random.choice(moves))
            else:
                board.reset()
            last_auto_move = time.time()

        renderer.render(board)
        screen.blit(renderer.surface, (0, 0))

        t0 = time.time()
        input_tensor = renderer.to_tensor()
        styled_tensor = stylize(model, input_tensor, alpha)
        styled_surface = tensor_to_surface(styled_tensor)
        dt = time.time() - t0
        frame_times.append(dt)
        if len(frame_times) > 60:
            frame_times.pop(0)

        screen.blit(styled_surface, (BOARD_SIZE, 0))

        avg_ms = sum(frame_times) / len(frame_times) * 1000
        avg_fps = 1000 / avg_ms if avg_ms > 0 else 0
        hud = (f"[{current_style}] {STYLE_NAMES[current_style]}  "
               f"alpha={alpha:.2f}  {avg_fps:.0f} fps  ({avg_ms:.1f}ms)"
               f"  {'AUTO' if auto_play else ''}")
        screen.blit(hud_font.render(hud, True, (255, 255, 0)), (5, 5))
        controls = "SPC=move  A=auto  UP/DN=alpha  1-4=style  R=reset  Q=quit"
        screen.blit(hud_font.render(controls, True, (160, 160, 160)),
                    (5, BOARD_SIZE - 22))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == '__main__':
    main()
