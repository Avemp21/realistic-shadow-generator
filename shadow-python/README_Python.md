# Realistic Shadow Generator (Python)

## Overview

This project is a small command‑line tool that takes a cut‑out object (with transparency) and places it into a background image with a **believable, directional shadow**. The goal isn’t physically perfect light simulation — it’s to make the composite look *convincing* and grounded.

The shadow is generated from the actual silhouette of the object, not from a fake “drop shadow” effect.

I built this as a take‑home style graphics / image processing challenge.

---

## What it does

- Uses the object’s real silhouette to create the shadow
- Lets you control:
  - Light direction (angle)
  - Light elevation
- Produces:
  - A dark, sharp **contact shadow** at the ground
  - A softer, lighter shadow as it stretches away
- Supports an optional depth map to slightly warp the shadow
- Writes debug outputs so you can inspect what’s going on

---

## Outputs

When you run the script, it writes:

- `composite.png` – final result
- `shadow_only.png` – the generated shadow (grayscale)
- `mask_debug.png` – the silhouette mask used

---

## Requirements

- Python 3.9+
- OpenCV
- NumPy

Install dependencies:

```bash
pip install opencv-python numpy
```

---

## How to run

Basic usage:

```bash
python shadow_generator.py \
  --foreground foreground.png \
  --background background.jpg \
  --out results
```

If you have a separate mask:

```bash
python shadow_generator.py \
  --foreground foreground.png \
  --mask mask.png \
  --background background.jpg \
  --angle 140 \
  --elevation 18 \
  --out results
```
---

## How it works

1. The alpha channel (or mask) is converted into a clean silhouette.
2. That silhouette is projected onto the floor using the light direction and elevation.
3. This creates a “shadow density” image rather than a hard binary shape.
4. The shadow is shaped using:
   - A strong, tight contact shadow at the ground
   - Increasing blur and fading as the shadow gets farther away
5. The background is darkened using this shadow.
6. The foreground object is composited on top.

---

## Notes

- This is not a filter or a fake drop shadow.
- The shadow always comes from the real shape of the object.
- The parameters are intentionally exposed so the look can be tuned per scene.