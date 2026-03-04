# gamediffusion

Real-time neural style transfer applied to game frames. Proof of concept using a chess board as the input source.

Uses Johnson et al. feedforward style transfer networks — a single forward pass per frame, no iterative denoising. Runs at 30-130+ fps depending on resolution and GPU.

## Architecture

```
Game frame (pygame surface)
        |
  numpy -> CUDA tensor
        |
  TransformerNet forward pass (~1.7M params, fp16)
        |
  styled tensor -> pygame surface
        |
  side-by-side display (original | styled)
```

## Usage

```
pip install torch pygame python-chess numpy Pillow
python gamediffusion.py
```

Four pretrained style models (~7MB each) are downloaded automatically on first run.

## Controls

| Key | Action |
|-----|--------|
| `SPACE` | Random move |
| `A` | Toggle auto-play |
| `UP/DOWN` | Adjust style blend (0.0 = original, 1.0 = full style) |
| `1-4` | Switch style (candy, mosaic, rain princess, udnie) |
| `R` | Reset board |
| `Q/ESC` | Quit |

## Requirements

- Python 3.10+
- PyTorch with CUDA
- NVIDIA GPU

## Pretrained Models

Style weights from the [PyTorch fast neural style example](https://github.com/pytorch/examples/tree/main/fast_neural_style), trained on MS COCO with perceptual loss against VGG-16.

## Next Steps

The chess board is a stand-in. The same pipeline works on any pixel source — screen capture via DXGI, webcam, or any game running in a window. The feedforward network preserves spatial structure without ControlNet because it never hallucinates content, only transforms color and texture.
