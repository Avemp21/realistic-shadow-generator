import fs from "node:fs";
import path from "node:path";
import sharp from "sharp";
function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
}
function idx(x, y, w) {
    return (y * w + x);
}
function rgbaIndex(x, y, w) {
    return (y * w + x) * 4;
}
async function readAsRGBA(filePath) {
    const { data, info } = await sharp(filePath)
        .ensureAlpha()
        .raw()
        .toBuffer({ resolveWithObject: true });
    return {
        w: info.width,
        h: info.height,
        data: new Uint8Array(data),
    };
}
async function writeGrayPNG(filePath, w, h, gray) {
    // gray is 0..255 length w*h
    const rgba = new Uint8Array(w * h * 4);
    for (let i = 0; i < w * h; i++) {
        const g = gray[i];
        rgba[i * 4 + 0] = g;
        rgba[i * 4 + 1] = g;
        rgba[i * 4 + 2] = g;
        rgba[i * 4 + 3] = 255;
    }
    await sharp(rgba, { raw: { width: w, height: h, channels: 4 } })
        .png()
        .toFile(filePath);
}
async function writeRGBA(filePath, img) {
    await sharp(img.data, { raw: { width: img.w, height: img.h, channels: 4 } })
        .png()
        .toFile(filePath);
}
function makeMaskFromAlpha(fg, alphaThreshold = 10) {
    const m = new Uint8Array(fg.w * fg.h);
    const d = fg.data;
    for (let i = 0; i < fg.w * fg.h; i++) {
        const a = d[i * 4 + 3];
        m[i] = a > alphaThreshold ? 255 : 0;
    }
    return m;
}
function findFeetY(mask, w, h) {
    for (let y = h - 1; y >= 0; y--) {
        for (let x = 0; x < w; x++) {
            if (mask[idx(x, y, w)] > 0)
                return y;
        }
    }
    return h - 1;
}
/**
 * Approx distance transform (fast-ish) using 2-pass chamfer.
 * Returns normalized distance 0..1 (0 at contact pixels).
 */
function distanceTransformApprox(binaryContact, w, h) {
    // contact pixels are 255 => distance 0
    const INF = 1e9;
    const dist = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++)
        dist[i] = (binaryContact[i] > 0) ? 0 : INF;
    // weights
    const w1 = 1.0;
    const w2 = 1.41421356;
    // forward pass
    for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
            const i = idx(x, y, w);
            let best = dist[i];
            if (x > 0)
                best = Math.min(best, dist[idx(x - 1, y, w)] + w1);
            if (y > 0)
                best = Math.min(best, dist[idx(x, y - 1, w)] + w1);
            if (x > 0 && y > 0)
                best = Math.min(best, dist[idx(x - 1, y - 1, w)] + w2);
            if (x < w - 1 && y > 0)
                best = Math.min(best, dist[idx(x + 1, y - 1, w)] + w2);
            dist[i] = best;
        }
    }
    // backward pass
    for (let y = h - 1; y >= 0; y--) {
        for (let x = w - 1; x >= 0; x--) {
            const i = idx(x, y, w);
            let best = dist[i];
            if (x < w - 1)
                best = Math.min(best, dist[idx(x + 1, y, w)] + w1);
            if (y < h - 1)
                best = Math.min(best, dist[idx(x, y + 1, w)] + w1);
            if (x < w - 1 && y < h - 1)
                best = Math.min(best, dist[idx(x + 1, y + 1, w)] + w2);
            if (x > 0 && y < h - 1)
                best = Math.min(best, dist[idx(x - 1, y + 1, w)] + w2);
            dist[i] = best;
        }
    }
    // normalize to 0..1
    let maxD = 0;
    for (let i = 0; i < w * h; i++) {
        const v = dist[i];
        if (v < INF && v > maxD)
            maxD = v;
    }
    if (maxD <= 0)
        maxD = 1;
    for (let i = 0; i < w * h; i++) {
        const v = dist[i];
        dist[i] = v >= INF ? 1.0 : (v / maxD);
    }
    return dist;
}
/**
 * Separable Gaussian blur on float field.
 * radius derived from sigma; edges clamped.
 */
function gaussianBlurFloat(src, w, h, sigma) {
    if (sigma <= 0.01)
        return src.slice();
    const radius = Math.max(1, Math.floor(sigma * 3.0));
    const kernel = new Float32Array(radius * 2 + 1);
    let sum = 0;
    for (let i = -radius; i <= radius; i++) {
        const v = Math.exp(-(i * i) / (2 * sigma * sigma));
        kernel[i + radius] = v;
        sum += v;
    }
    for (let i = 0; i < kernel.length; i++)
        kernel[i] /= sum;
    const tmp = new Float32Array(w * h);
    const out = new Float32Array(w * h);
    // horizontal
    for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
            let acc = 0;
            for (let k = -radius; k <= radius; k++) {
                const xx = clamp(x + k, 0, w - 1);
                acc += src[idx(xx, y, w)] * kernel[k + radius];
            }
            tmp[idx(x, y, w)] = acc;
        }
    }
    // vertical
    for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
            let acc = 0;
            for (let k = -radius; k <= radius; k++) {
                const yy = clamp(y + k, 0, h - 1);
                acc += tmp[idx(x, yy, w)] * kernel[k + radius];
            }
            out[idx(x, y, w)] = acc;
        }
    }
    return out;
}
/**
 * Projects mask pixels onto floor plane using angle + elevation.
 * Returns occupancy (float 0..1).
 */
function projectMaskToFloor(mask, fw, fh, bw, bh, placeX, groundY, angleDeg, elevationDeg) {
    const angle = (angleDeg % 360) * Math.PI / 180;
    const elev = clamp(elevationDeg, 2, 85) * Math.PI / 180;
    const cosA = Math.cos(angle);
    const sinA = Math.sin(angle);
    const tanE = Math.tan(elev);
    const feetY = findFeetY(mask, fw, fh);
    const occ = new Float32Array(bw * bh);
    // splat points
    for (let y = 0; y < fh; y++) {
        for (let x = 0; x < fw; x++) {
            if (mask[idx(x, y, fw)] === 0)
                continue;
            const height = Math.max(0, feetY - y);
            const disp = height / (tanE + 1e-6);
            const xb = Math.round(placeX + x + cosA * disp);
            const yb = Math.round(groundY + sinA * disp);
            if (xb >= 0 && xb < bw && yb >= 0 && yb < bh) {
                occ[idx(xb, yb, bw)] += 1.0;
            }
        }
    }
    // normalize
    let maxV = 0;
    for (let i = 0; i < occ.length; i++)
        if (occ[i] > maxV)
            maxV = occ[i];
    if (maxV > 0)
        for (let i = 0; i < occ.length; i++)
            occ[i] /= maxV;
    // small blur to reduce aliasing (don’t destroy silhouette)
    return gaussianBlurFloat(occ, bw, bh, 0.8);
}
/**
 * Create a sharp contact line from the bottom-most mask pixels, mapped to background.
 */
function buildContactMask(mask, fw, fh, bw, bh, placeX, groundY) {
    const contact = new Uint8Array(bw * bh);
    const feetY = findFeetY(mask, fw, fh);
    for (let x = 0; x < fw; x++) {
        if (mask[idx(x, feetY, fw)] > 0) {
            const xb = placeX + x;
            if (xb >= 0 && xb < bw && groundY >= 0 && groundY < bh) {
                contact[idx(xb, groundY, bw)] = 255;
            }
        }
    }
    // thicken a bit
    const out = new Uint8Array(bw * bh);
    for (let y = 0; y < bh; y++) {
        for (let x = 0; x < bw; x++) {
            const v = contact[idx(x, y, bw)];
            if (!v)
                continue;
            for (let dy = -1; dy <= 1; dy++) {
                for (let dx = -1; dx <= 1; dx++) {
                    const xx = x + dx;
                    const yy = y + dy;
                    if (xx >= 0 && xx < bw && yy >= 0 && yy < bh)
                        out[idx(xx, yy, bw)] = 255;
                }
            }
        }
    }
    return out;
}
/**
 * Shapes shadow with:
 * - distance-based blur mixing (near vs far)
 * - distance-based opacity fade
 * - strong contact line
 */
function shapeShadow(occ, contact, bw, bh, groundY, strength, contactStrength, maxAlpha) {
    // floor clip
    const occFloor = occ.slice();
    for (let y = 0; y < bh; y++) {
        if (y < groundY) {
            for (let x = 0; x < bw; x++)
                occFloor[idx(x, y, bw)] = 0;
        }
    }
    const dist = distanceTransformApprox(contact, bw, bh); // 0 at contact
    const near = gaussianBlurFloat(occFloor, bw, bh, 1.2);
    const far = gaussianBlurFloat(occFloor, bw, bh, 14.0);
    const alpha = new Uint8Array(bw * bh);
    for (let i = 0; i < bw * bh; i++) {
        const d = dist[i]; // 0..1
        // blur mix: further => more far-blur
        const mix = Math.pow(d, 0.85);
        const soft = near[i] * (1 - mix) + far[i] * mix;
        // opacity falloff: further => fainter
        const fade = clamp(1.0 - 1.15 * d, 0.0, 1.0);
        // contact: tight + strong
        const c = (contact[i] / 255.0);
        const contactTerm = c * contactStrength;
        const shadow = clamp(soft * fade * strength + contactTerm, 0.0, 1.0);
        alpha[i] = clamp(Math.round(shadow * maxAlpha), 0, 255);
    }
    return alpha;
}
/**
 * Optional depth warp: shift shadow pixels along light direction by depth deviation.
 * depth is grayscale 0..255 same size as background.
 */
function warpShadowWithDepth(shadow, depth, bw, bh, angleDeg, warpPx) {
    if (warpPx <= 0)
        return shadow;
    const angle = (angleDeg % 360) * Math.PI / 180;
    const cosA = Math.cos(angle);
    const sinA = Math.sin(angle);
    // compute median depth of shadow pixels
    const vals = [];
    for (let i = 0; i < bw * bh; i++)
        if (shadow[i] > 0)
            vals.push(depth[i]);
    if (vals.length === 0)
        return shadow;
    vals.sort((a, b) => a - b);
    const med = vals[Math.floor(vals.length / 2)];
    const out = new Uint8Array(bw * bh);
    for (let y = 0; y < bh; y++) {
        for (let x = 0; x < bw; x++) {
            const a = shadow[idx(x, y, bw)];
            if (a === 0)
                continue;
            const d = depth[idx(x, y, bw)];
            const dn = (d - med) / 255.0; // -1..1-ish
            const shift = dn * warpPx;
            const xx = Math.round(x - cosA * shift);
            const yy = Math.round(y - sinA * shift);
            if (xx >= 0 && xx < bw && yy >= 0 && yy < bh) {
                const j = idx(xx, yy, bw);
                if (a > out[j])
                    out[j] = a;
            }
        }
    }
    return out;
}
function composite(bg, fg, placeX, placeY, shadowAlpha) {
    const out = new Uint8Array(bg.data); // copy
    const bw = bg.w, bh = bg.h;
    // apply shadow: darken background (multiply by (1 - a))
    for (let y = 0; y < bh; y++) {
        for (let x = 0; x < bw; x++) {
            const a = shadowAlpha[idx(x, y, bw)] / 255.0;
            if (a <= 0)
                continue;
            const k = 1.0 - a;
            const p = rgbaIndex(x, y, bw);
            out[p + 0] = Math.round(out[p + 0] * k);
            out[p + 1] = Math.round(out[p + 1] * k);
            out[p + 2] = Math.round(out[p + 2] * k);
        }
    }
    // alpha composite fg onto out
    for (let y = 0; y < fg.h; y++) {
        const yy = placeY + y;
        if (yy < 0 || yy >= bh)
            continue;
        for (let x = 0; x < fg.w; x++) {
            const xx = placeX + x;
            if (xx < 0 || xx >= bw)
                continue;
            const fp = rgbaIndex(x, y, fg.w);
            const a = fg.data[fp + 3] / 255.0;
            if (a <= 0)
                continue;
            const bp = rgbaIndex(xx, yy, bw);
            out[bp + 0] = Math.round(fg.data[fp + 0] * a + out[bp + 0] * (1 - a));
            out[bp + 1] = Math.round(fg.data[fp + 1] * a + out[bp + 1] * (1 - a));
            out[bp + 2] = Math.round(fg.data[fp + 2] * a + out[bp + 2] * (1 - a));
            out[bp + 3] = 255;
        }
    }
    return { w: bw, h: bh, data: out };
}
function parseArgs(argv) {
    const out = {};
    for (let i = 2; i < argv.length; i++) {
        const a = argv[i];
        if (!a.startsWith("--"))
            continue;
        const key = a.slice(2);
        const next = argv[i + 1];
        if (!next || next.startsWith("--")) {
            out[key] = true;
        }
        else {
            out[key] = next;
            i++;
        }
    }
    return out;
}
async function main() {
    const args = parseArgs(process.argv);
    const fgPath = String(args["foreground"] ?? "");
    const bgPath = String(args["background"] ?? "");
    const outDir = String(args["out"] ?? "results");
    if (!fgPath || !bgPath) {
        console.error("Usage: node dist/shadow_generator.js --foreground fg.png --background bg.jpg [--depth depth.png] [--out results] ...");
        process.exit(1);
    }
    const angle = Number(args["angle"] ?? 140);
    const elevation = Number(args["elevation"] ?? 18);
    const strength = Number(args["strength"] ?? 0.90);
    const contactStrength = Number(args["contact_strength"] ?? 1.35);
    const maxAlpha = Number(args["max_alpha"] ?? 210);
    const warpPx = Number(args["depth_warp_px"] ?? 0.0);
    fs.mkdirSync(outDir, { recursive: true });
    const bg = await readAsRGBA(bgPath);
    // Read fg and auto-scale to reasonable width fraction (so it doesn't become microscopic/huge)
    let fg = await readAsRGBA(fgPath);
    // Auto-scale foreground to ~25% of background width (you can override by editing this)
    const targetW = Math.round(bg.w * 0.25);
    const scale = targetW / fg.w;
    if (scale > 0.05 && Math.abs(scale - 1.0) > 0.01) {
        const { data, info } = await sharp(fg.data, { raw: { width: fg.w, height: fg.h, channels: 4 } })
            .resize({ width: targetW })
            .raw()
            .toBuffer({ resolveWithObject: true });
        fg = { w: info.width, h: info.height, data: new Uint8Array(data) };
    }
    const mask = makeMaskFromAlpha(fg, 10);
    // Floor plane: for your room background, wood floor starts ~ lower 22% => around 0.78*h
    // Keep it explicit & stable. You can tune with --ground_y.
    const groundY = args["ground_y"] ? Number(args["ground_y"]) : Math.round(bg.h * 0.78);
    // Place x default: centered. You can override with --x.
    const placeX = args["x"] ? Number(args["x"]) : Math.round((bg.w - fg.w) / 2);
    // Place y so feet touches the floor line
    const feetY = findFeetY(mask, fg.w, fg.h);
    const placeY = groundY - feetY;
    // Contact mask (tight line on the floor)
    const contact = buildContactMask(mask, fg.w, fg.h, bg.w, bg.h, placeX, groundY);
    // Projection occupancy
    const occ = projectMaskToFloor(mask, fg.w, fg.h, bg.w, bg.h, placeX, groundY, angle, elevation);
    // Shadow alpha
    let shadow = shapeShadow(occ, contact, bg.w, bg.h, groundY, strength, contactStrength, maxAlpha);
    // Optional depth warp (bonus)
    if (args["depth"]) {
        const depthImg = await readAsRGBA(String(args["depth"]));
        if (depthImg.w !== bg.w || depthImg.h !== bg.h) {
            throw new Error("Depth map must match background size.");
        }
        // use R channel as grayscale
        const depth = new Uint8Array(bg.w * bg.h);
        for (let i = 0; i < bg.w * bg.h; i++)
            depth[i] = depthImg.data[i * 4 + 0];
        shadow = warpShadowWithDepth(shadow, depth, bg.w, bg.h, angle, warpPx);
    }
    // Debug outputs
    await writeGrayPNG(path.join(outDir, "mask_debug.png"), fg.w, fg.h, mask);
    await writeGrayPNG(path.join(outDir, "shadow_only.png"), bg.w, bg.h, shadow);
    const comp = composite(bg, fg, placeX, placeY, shadow);
    await writeRGBA(path.join(outDir, "composite.png"), comp);
    console.log("✅ Wrote outputs to:", outDir);
    console.log(`   placeX=${placeX}, placeY=${placeY}, groundY=${groundY}`);
    console.log(`   angle=${angle}, elevation=${elevation}`);
}
main().catch((e) => {
    console.error("ERROR:", e);
    process.exit(1);
});
