import argparse
import os
import math
import cv2
import numpy as np


def load_rgba(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Failed to load: {path}")
    if img.ndim != 3:
        raise ValueError(f"Expected HxWxC: {path}")
    if img.shape[2] == 3:
        a = np.full(img.shape[:2], 255, np.uint8)
        img = np.dstack([img, a])
    if img.shape[2] != 4:
        raise ValueError(f"Expected RGBA: {path}")
    return img


def load_bgr(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to load: {path}")
    return img


def load_gray(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to load: {path}")
    return img


def resize_rgba(img: np.ndarray, scale: float) -> np.ndarray:
    if abs(scale - 1.0) < 1e-6:
        return img
    h, w = img.shape[:2]
    nh = max(1, int(round(h * scale)))
    nw = max(1, int(round(w * scale)))
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)


def keep_largest_component(mask_u8: np.ndarray) -> np.ndarray:
    # mask_u8: 0/255
    num, labels, stats, _ = cv2.connectedComponentsWithStats((mask_u8 > 0).astype(np.uint8), connectivity=8)
    if num <= 1:
        return mask_u8
    # skip background label 0; pick largest foreground
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    out = (labels == largest).astype(np.uint8) * 255
    return out


def extract_mask_robust(fg_rgba: np.ndarray) -> np.ndarray:
    """
    Robust mask:
    - If alpha is meaningful, threshold alpha.
    - If alpha is basically constant (common when PNG isn't a real cutout), chroma-key black background.
    - Then keep largest component and clean.
    """
    bgr = fg_rgba[:, :, :3]
    a = fg_rgba[:, :, 3]

    a_std = float(np.std(a))
    a_mean = float(np.mean(a))

    # Case 1: real alpha
    if a_std > 5.0:  # has variation
        mask = (a >= 15).astype(np.uint8) * 255
    else:
        # Case 2: "fake" alpha (almost constant) -> key out near-black background
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        # pixels brighter than small threshold are foreground
        mask = (gray > 10).astype(np.uint8) * 255

    # Clean noise
    mask = keep_largest_component(mask)
    mask = cv2.medianBlur(mask, 5)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=2)
    mask = keep_largest_component(mask)

    # Fill holes
    inv = (mask == 0).astype(np.uint8) * 255
    dist = cv2.distanceTransform(inv, cv2.DIST_L2, 5)
    # not perfect hole fill, but helps small holes
    mask = np.where(dist < 2, 255, mask).astype(np.uint8)

    return mask


def find_feet_y(mask: np.ndarray) -> int:
    ys = np.where(mask > 0)[0]
    return int(ys.max()) if ys.size else (mask.shape[0] - 1)


def auto_detect_wood_floor_y(bg_bgr: np.ndarray) -> int:
    h, w = bg_bgr.shape[:2]
    gray = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.abs(gy)

    start = int(h * 0.50)
    end = int(h * 0.92)
    if end <= start + 10:
        return int(h * 0.75)

    scores = []
    for y in range(start, end):
        edge = float(mag[max(0, y-2):min(h, y+3), :].mean())
        above = float(gray[max(0, y-10):max(0, y-2), :].mean()) if y >= 10 else float(gray[:y, :].mean())
        below = float(gray[min(h, y+2):min(h, y+14), :].mean()) if y + 14 < h else float(gray[y:, :].mean())
        jump = max(0.0, below - above)
        scores.append(edge * (1.0 + 3.0 * (jump / 255.0)))

    best = int(np.argmax(np.array(scores)))
    return start + best


def contact_footprint(mask: np.ndarray) -> np.ndarray:
    feet_y = find_feet_y(mask)
    h, w = mask.shape

    # tight band near bottom
    band = np.zeros_like(mask)
    band[max(0, feet_y - 3):feet_y + 1, :] = mask[max(0, feet_y - 3):feet_y + 1, :]

    # erode to keep it tight
    band = cv2.erode(band, np.ones((3, 3), np.uint8), iterations=1)

    line = np.zeros_like(mask)
    for x in range(w):
        ys = np.where(band[:, x] > 0)[0]
        if ys.size:
            line[int(ys.max()), x] = 255

    # slightly thicken so it isn't broken
    line = cv2.dilate(line, np.ones((3, 3), np.uint8), iterations=1)
    return line


def max_splat_u8(dst: np.ndarray, xs: np.ndarray, ys: np.ndarray, vals: np.ndarray):
    h, w = dst.shape
    ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    if not np.any(ok):
        return
    xs = xs[ok].astype(np.int64)
    ys = ys[ok].astype(np.int64)
    vals = vals[ok].astype(np.uint8)
    idx = ys * w + xs
    flat = dst.ravel()
    np.maximum.at(flat, idx, vals)


def project_mask_to_floor(mask_fg, bg_h, bg_w, place_x, ground_y, angle_deg, elevation_deg) -> np.ndarray:
    angle = math.radians(angle_deg % 360.0)
    elev = math.radians(max(2.0, min(85.0, elevation_deg)))
    tan_e = math.tan(elev)
    cos_a, sin_a = math.cos(angle), math.sin(angle)

    feet_y = find_feet_y(mask_fg)
    ys, xs = np.where(mask_fg > 0)
    if xs.size == 0:
        return np.zeros((bg_h, bg_w), np.float32)

    height = (feet_y - ys).astype(np.float32)
    height = np.maximum(height, 0.0)
    disp = height / (tan_e + 1e-6)

    x_bg = np.round(place_x + xs.astype(np.float32) + cos_a * disp).astype(np.int32)
    y_bg = np.round(ground_y + sin_a * disp).astype(np.int32)

    occ = np.zeros((bg_h, bg_w), np.float32)

    ok = (x_bg >= 0) & (x_bg < bg_w) & (y_bg >= 0) & (y_bg < bg_h)
    x_bg = x_bg[ok].astype(np.int64)
    y_bg = y_bg[ok].astype(np.int64)

    # accumulate density (then normalize)
    np.add.at(occ, (y_bg, x_bg), 1.0)

    if occ.max() > 0:
        occ /= occ.max()

    # small blur only to reduce jaggies, DO NOT threshold/binarize
    occ = cv2.GaussianBlur(occ, (0, 0), 0.9)
    return occ


def project_contact_to_floor(contact_fg, bg_h, bg_w, place_x, ground_y) -> np.ndarray:
    ys, xs = np.where(contact_fg > 0)
    if xs.size == 0:
        return np.zeros((bg_h, bg_w), np.uint8)
    x_bg = (place_x + xs).astype(np.int32)
    y_bg = np.full_like(x_bg, ground_y, dtype=np.int32)
    contact = np.zeros((bg_h, bg_w), np.uint8)
    ok = (x_bg >= 0) & (x_bg < bg_w) & (y_bg >= 0) & (y_bg < bg_h)
    contact[y_bg[ok], x_bg[ok]] = 255
    contact = cv2.dilate(contact, np.ones((3, 3), np.uint8), iterations=1)
    return contact


def shape_shadow(occ_f, contact_bg, ground_y, strength, contact_strength, max_alpha) -> np.ndarray:
    h, w = occ_f.shape

    # Clip to floor only
    floor = np.zeros((h, w), np.float32)
    floor[ground_y:, :] = 1.0
    occ_f = occ_f * floor

    # Distance from contact
    inv = np.where(contact_bg > 0, 0, 255).astype(np.uint8)
    dist = cv2.distanceTransform(inv, cv2.DIST_L2, 5).astype(np.float32)
    if dist.max() > 0:
        dist /= dist.max()

    # opacity falloff with distance (keeps silhouette stronger near contact)
    fade = np.clip(1.0 - 1.10 * dist, 0.0, 1.0)

    # blur increases with distance but keep silhouette by blending lightly
    near = cv2.GaussianBlur(occ_f, (0, 0), 1.2)
    far  = cv2.GaussianBlur(occ_f, (0, 0), 10.0)
    blur_mix = np.clip(dist ** 0.85, 0.0, 1.0)
    soft = near * (1.0 - blur_mix) + far * blur_mix

    # Apply fade AFTER blur so shape doesn't become a blob
    soft = soft * fade

    # Strong contact shadow: tight and dark
    c = (contact_bg.astype(np.float32) / 255.0)
    c = cv2.GaussianBlur(c, (0, 0), 0.6)  # keep sharp
    contact = np.clip(c * contact_strength, 0.0, 1.0)

    out = np.clip(soft * strength + contact, 0.0, 1.0)
    alpha = np.clip(out * float(max_alpha), 0.0, 255.0).astype(np.uint8)
    return alpha


def warp_shadow_with_depth(shadow_alpha: np.ndarray, depth: np.ndarray, angle_deg: float, warp_px: float) -> np.ndarray:
    if warp_px <= 0:
        return shadow_alpha
    h, w = shadow_alpha.shape
    if depth.shape[:2] != (h, w):
        raise ValueError("Depth map must match background size")

    angle = math.radians(angle_deg % 360.0)
    cos_a, sin_a = math.cos(angle), math.sin(angle)

    sy, sx = np.where(shadow_alpha > 0)
    if sx.size == 0:
        return shadow_alpha

    d = depth[sy, sx].astype(np.float32)
    d0 = float(np.median(d))
    dn = (d - d0) / 255.0
    shift = dn * warp_px

    wx = np.round(sx.astype(np.float32) - cos_a * shift).astype(np.int32)
    wy = np.round(sy.astype(np.float32) - sin_a * shift).astype(np.int32)

    out = np.zeros_like(shadow_alpha)
    max_splat_u8(out, wx, wy, shadow_alpha[sy, sx])
    return out


def composite(bg_bgr, fg_rgba, x, y, shadow_alpha) -> np.ndarray:
    out = bg_bgr.copy().astype(np.float32)

    sa = shadow_alpha.astype(np.float32) / 255.0
    out *= (1.0 - sa[..., None])

    fh, fw = fg_rgba.shape[:2]
    fg_rgb = fg_rgba[:, :, :3].astype(np.float32)
    fg_a = (fg_rgba[:, :, 3].astype(np.float32) / 255.0)[..., None]

    roi = out[y:y + fh, x:x + fw, :]
    roi = fg_rgb * fg_a + roi * (1.0 - fg_a)
    out[y:y + fh, x:x + fw, :] = roi

    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--foreground", required=True)
    ap.add_argument("--background", required=True)
    ap.add_argument("--depth", default=None)

    ap.add_argument("--angle", type=float, default=140.0)
    ap.add_argument("--elevation", type=float, default=18.0)

    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--x", type=int, default=None)
    ap.add_argument("--ground_y", type=int, default=None)

    # Strong defaults so you ALWAYS see a shadow
    ap.add_argument("--strength", type=float, default=0.95)
    ap.add_argument("--contact_strength", type=float, default=1.25)
    ap.add_argument("--max_alpha", type=int, default=240)

    ap.add_argument("--depth_warp_px", type=float, default=0.0)
    ap.add_argument("--out", default="results")

    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    bg = load_bgr(args.background)
    bg_h, bg_w = bg.shape[:2]

    fg = load_rgba(args.foreground)
    fg = resize_rgba(fg, args.scale)

    mask = extract_mask_robust(fg)
    fh, fw = mask.shape
    feet_y = find_feet_y(mask)

    ground_y = int(args.ground_y) if args.ground_y is not None else auto_detect_wood_floor_y(bg)

    # snap fg to floor
    place_y = ground_y - feet_y
    place_x = int((bg_w - fw) // 2) if args.x is None else int(args.x)

    # clamp
    place_x = max(0, min(place_x, bg_w - fw))
    place_y = max(0, min(place_y, bg_h - fh))

    # keep consistent ground_y after clamp
    ground_y = place_y + feet_y

    contact_fg = contact_footprint(mask)
    contact_bg = project_contact_to_floor(contact_fg, bg_h, bg_w, place_x, ground_y)

    occ_f = project_mask_to_floor(mask, bg_h, bg_w, place_x, ground_y, args.angle, args.elevation)
    shadow_alpha = shape_shadow(
        occ_f, contact_bg, ground_y,
        strength=float(args.strength),
        contact_strength=float(args.contact_strength),
        max_alpha=int(args.max_alpha),
    )

    if args.depth is not None:
        depth = load_gray(args.depth)
        shadow_alpha = warp_shadow_with_depth(shadow_alpha, depth, args.angle, float(args.depth_warp_px))

    result = composite(bg, fg, place_x, place_y, shadow_alpha)

    cv2.imwrite(os.path.join(args.out, "mask_debug.png"), mask)
    cv2.imwrite(os.path.join(args.out, "shadow_only.png"), shadow_alpha)
    cv2.imwrite(os.path.join(args.out, "composite.png"), result)

    print("✅ Wrote outputs to:", args.out)
    print(f"   placement x={place_x}, y={place_y}")
    print(f"   ground_y={ground_y} (auto={args.ground_y is None})")
    print(f"   light angle={args.angle}, elevation={args.elevation}")


if __name__ == "__main__":
    main()
