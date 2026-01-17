# Realistic Shadow Generator (TypeScript / Node.js)

## Overview

This is a Node.js + TypeScript version of the same idea: take a cut‑out object and place it into a background image with a **directional, silhouette‑accurate shadow** that actually looks like it belongs in the scene.

This does not use any built‑in “drop shadow” effects. The shadow is generated from the object’s real shape.

---

## What it does

- Builds the shadow from the object’s actual silhouette
- Supports:
  - Light angle
  - Light elevation
- Produces:
  - A sharp, dark contact shadow
  - A softer, lighter shadow further away
- Optional depth map support for slight shadow warping
- Writes debug images so you can inspect each stage

---

## Outputs

The tool writes:

- `composite.png` – final result
- `shadow_only.png` – the shadow mask (debug)
- `mask_debug.png` – silhouette mask used for projection

---

## Requirements

- Node.js 18+
- npm

Install dependencies:

```bash
npm install
```

Build:

```bash
npm run build
```

---

## How to run

Basic usage:

```bash
npm run start -- \
  --foreground foreground.png \
  --background background.jpg \
  --out results
```

With manual floor position:

```bash
npm run start -- \
  --foreground foreground.png \
  --background background.jpg \
  --ground_y 560 \
  --angle 140 \
  --elevation 18 \
  --out results
```

---

## How it works 

1. The alpha channel of the foreground image is turned into a silhouette mask.
2. Every pixel of that mask is projected onto the floor using the light direction and elevation.
3. This creates a floating “shadow field” rather than a flat stamp.
4. The shadow is shaped using:
   - A tight, strong contact shadow
   - Increasing blur and fading with distance
5. The background is darkened using this shadow.
6. The object is composited on top.

If a depth map is provided, the shadow is gently warped along the light direction to follow height changes.

---

## Notes

- The shadow always comes from the real object shape.
- No fake drop‑shadow filters are used.
- The goal is visual believability, not heavy physics simulation.
- All important parameters are exposed so the look can be tuned per image.

---

## Design goal

The main goal is simple:

> Make the object feel like it is actually touching the floor.

The contact shadow and the soft falloff are what sell that illusion.
