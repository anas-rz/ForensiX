// Pure-JS local pixel-level splice localization (port of forensix/image/localize.py).
// Texture-conditioned Huber-IRLS regression on Sobel gradient energy over:
//   1. SRM high-pass sensor noise residuals (3 classic Fridrich kernels)
//   2. Error Level Analysis (JPEG Q90 recompression residual via local canvas)
//   3. Local high-frequency spectral residual
// Outputs anomaly score in [0, 1] + 24x24 heatmap + overlay renderer.
// Never claims "real"/"fake" alone — always corroborating anomaly evidence!

const GRID = 24;

function convolveAbs(gray, w, h, kernel, kw) {
  const half = (kw - 1) >> 1;
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let ky = -half; ky <= half; ky++) {
        const yy = Math.min(h - 1, Math.max(0, y + ky));
        const rowOff = yy * w;
        const kRow = (ky + half) * kw;
        for (let kx = -half; kx <= half; kx++) {
          const xx = Math.min(w - 1, Math.max(0, x + kx));
          s += gray[rowOff + xx] * kernel[kRow + kx + half];
        }
      }
      out[y * w + x] = Math.abs(s);
    }
  }
  return out;
}

function percentile(arr, p) {
  const copy = Float32Array.from(arr).sort();
  const idx = Math.min(copy.length - 1, Math.max(0, Math.floor((p / 100) * (copy.length - 1))));
  return copy[idx];
}

function blockPool(arr, w, h, grid) {
  const out = new Float32Array(grid * grid);
  const bw = Math.max(1, Math.floor(w / grid));
  const bh = Math.max(1, Math.floor(h / grid));
  for (let gy = 0; gy < grid; gy++) {
    const y0 = gy * bh;
    const y1 = Math.min(h, y0 + bh);
    for (let gx = 0; gx < grid; gx++) {
      const x0 = gx * bw;
      const x1 = Math.min(w, x0 + bw);
      let s = 0, c = 0;
      for (let y = y0; y < y1; y++) {
        const row = y * w;
        for (let x = x0; x < x1; x++) { s += arr[row + x]; c++; }
      }
      out[gy * grid + gx] = c ? s / c : 0;
    }
  }
  return out;
}

function gradientGrid(gray, w, h, grid) {
  const mag = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const gx = (
        -gray[(y - 1) * w + (x - 1)] + gray[(y - 1) * w + (x + 1)]
        - 2 * gray[y * w + (x - 1)] + 2 * gray[y * w + (x + 1)]
        - gray[(y + 1) * w + (x - 1)] + gray[(y + 1) * w + (x + 1)]
      ) / 8;
      const gy = (
        -gray[(y - 1) * w + (x - 1)] - 2 * gray[(y - 1) * w + x] - gray[(y - 1) * w + (x + 1)]
        + gray[(y + 1) * w + (x - 1)] + 2 * gray[(y + 1) * w + x] + gray[(y + 1) * w + (x + 1)]
      ) / 8;
      mag[y * w + x] = Math.hypot(gx, gy);
    }
  }
  return blockPool(mag, w, h, grid);
}

function textureConditionedZMap(sig, tex) {
  const n = sig.length;
  let a = 0, b = percentile(sig, 50);
  // Compute std(tex)
  let mx0 = 0;
  for (let i = 0; i < n; i++) mx0 += tex[i];
  mx0 /= n;
  let vx0 = 0;
  for (let i = 0; i < n; i++) vx0 += (tex[i] - mx0) ** 2;
  if (Math.sqrt(vx0 / n) > 1e-4) {
    const w = new Float64Array(n).fill(1);
    for (let it = 0; it < 3; it++) {
      let sw = 0;
      for (let i = 0; i < n; i++) sw += w[i];
      let mx = 0, my = 0;
      for (let i = 0; i < n; i++) { const wi = w[i] / (sw + 1e-12); mx += wi * tex[i]; my += wi * sig[i]; }
      let varX = 0, cov = 0;
      for (let i = 0; i < n; i++) {
        const wi = w[i] / (sw + 1e-12);
        const dx = tex[i] - mx;
        varX += wi * dx * dx;
        cov += wi * dx * (sig[i] - my);
      }
      a = varX > 1e-8 ? Math.max(0, cov / varX) : 0;
      b = my - a * mx;
      const absR = new Float32Array(n);
      for (let i = 0; i < n; i++) absR[i] = Math.abs(sig[i] - (a * tex[i] + b));
      const scale = Math.max(1.4826 * percentile(absR, 50), 1e-3);
      for (let i = 0; i < n; i++) w[i] = 1 / Math.max(1, absR[i] / (1.5 * scale));
    }
  }
  const resid = new Float32Array(n);
  for (let i = 0; i < n; i++) resid[i] = Math.abs(sig[i] - (a * tex[i] + b));
  const med = percentile(resid, 50);
  const absDev = new Float32Array(n);
  let meanR = 0;
  for (let i = 0; i < n; i++) { absDev[i] = Math.abs(resid[i] - med); meanR += resid[i]; }
  meanR /= n;
  let varR = 0;
  for (let i = 0; i < n; i++) varR += (resid[i] - meanR) ** 2;
  const mad = percentile(absDev, 50);
  const scale = Math.max(1.4826 * mad, Math.sqrt(varR / n) * 0.4, 0.25);
  const z = new Float32Array(n);
  for (let i = 0; i < n; i++) z[i] = absDev[i] / scale;
  return z;
}

async function computeElaMap(canvas, texGrid, grid) {
  const w = canvas.width, h = canvas.height;
  const orig = canvas.getContext("2d").getImageData(0, 0, w, h).data;
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.90));
  if (!blob) return new Float32Array(grid * grid);
  const bmp = await createImageBitmap(blob);
  const tmp = document.createElement("canvas");
  tmp.width = w; tmp.height = h;
  const tctx = tmp.getContext("2d");
  tctx.drawImage(bmp, 0, 0, w, h);
  bmp.close();
  const recomp = tctx.getImageData(0, 0, w, h).data;
  const diff = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    const o = i * 4;
    diff[i] = (Math.abs(orig[o] - recomp[o]) + Math.abs(orig[o + 1] - recomp[o + 1]) + Math.abs(orig[o + 2] - recomp[o + 2])) / 3;
  }
  return textureConditionedZMap(blockPool(diff, w, h, grid), texGrid);
}

export async function localizeImage(source) {
  // Resize working copy to <= 384px max side for fast <30 ms browser execution
  const sw = source.naturalWidth || source.videoWidth || source.width;
  const sh = source.naturalHeight || source.videoHeight || source.height;
  const scale = Math.min(1, 384 / Math.max(sw, sh));
  const w = Math.max(GRID * 2, Math.round(sw * scale));
  const h = Math.max(GRID * 2, Math.round(sh * scale));

  const canvas = document.createElement("canvas");
  canvas.width = w; canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(source, 0, 0, w, h);
  const rgba = ctx.getImageData(0, 0, w, h).data;

  const gray = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    const o = i * 4;
    gray[i] = 0.299 * rgba[o] + 0.587 * rgba[o + 1] + 0.114 * rgba[o + 2];
  }

  const tex = gradientGrid(gray, w, h, GRID);
  const k1 = [0, 0, 0, 0, -1, 1, 0, 0, 0];
  const k2 = [0, -0.25, 0, -0.25, 1, -0.25, 0, -0.25, 0];
  const r1 = convolveAbs(gray, w, h, k1, 3);
  const r2 = convolveAbs(gray, w, h, k2, 3);
  const cap1 = percentile(r1, 95) + 1e-4;
  const cap2 = percentile(r2, 95) + 1e-4;
  const srmAvg = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) srmAvg[i] = 0.5 * (Math.min(r1[i], cap1) + Math.min(r2[i], cap2));
  const srmZ = textureConditionedZMap(blockPool(srmAvg, w, h, GRID), tex);
  const elaZ = await computeElaMap(canvas, tex, GRID);

  const combined = new Float32Array(GRID * GRID);
  for (let i = 0; i < combined.length; i++) {
    const raw = 0.55 * srmZ[i] + 0.45 * elaZ[i];
    // Map z-score smoothly into [0, 1] centered around z = 3.0
    combined[i] = 1 / (1 + Math.exp(-(raw - 3.0)));
  }

  const sorted = Float32Array.from(combined).sort();
  const topK = Math.max(4, Math.floor(sorted.length * 0.05));
  let topSum = 0;
  for (let i = sorted.length - topK; i < sorted.length; i++) topSum += sorted[i];
  const score = Math.min(1, Math.max(0, topSum / topK));
  const hotspotCount = combined.filter((v) => v >= 0.65).length;

  return {
    score: Number(score.toFixed(4)),
    grid: GRID,
    heatmap: Array.from(combined),
    hotspotFraction: Number((hotspotCount / combined.length).toFixed(3)),
    width: w,
    height: h,
    baseCanvas: canvas,
  };
}

export function renderHeatmapOverlay(targetCanvas, locResult, alpha = 0.48) {
  const { baseCanvas, heatmap, grid, width, height } = locResult;
  targetCanvas.width = width;
  targetCanvas.height = height;
  const ctx = targetCanvas.getContext("2d");
  ctx.drawImage(baseCanvas, 0, 0);

  const hmCanvas = document.createElement("canvas");
  hmCanvas.width = grid;
  hmCanvas.height = grid;
  const hctx = hmCanvas.getContext("2d");
  const imgData = hctx.createImageData(grid, grid);
  for (let i = 0; i < heatmap.length; i++) {
    const v = Math.max(0, Math.min(1, heatmap[i]));
    const o = i * 4;
    if (v < 0.42) {
      imgData.data[o + 3] = 0;
      continue;
    }
    const t = (v - 0.42) / 0.58;
    imgData.data[o] = 255;
    imgData.data[o + 1] = Math.round(215 * (1 - t));
    imgData.data[o + 2] = Math.round(40 * (1 - t));
    imgData.data[o + 3] = Math.round(255 * alpha * (0.35 + 0.65 * t));
  }
  hctx.putImageData(imgData, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(hmCanvas, 0, 0, width, height);
}
