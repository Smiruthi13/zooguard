// Paints the reserve once, as a smooth picture, from the simulator's grid.
export const PX = 14; // picture pixels per 50 m cell

export const LOOK = {
  dusk: {
    ground: '#46543c', SCRUB: '#2f4a38', FOREST: '#17382f', deep: '#0b2420', WATER: '#2f6f86', TRAIL: '#8d7650', ROAD: '#8f9a97', VILLAGE: '#5b5342',
    outside: 'rgba(7,22,22,0.42)', fence: '#e6dfc4', tree: '#0f2c25', treeLight: '#245042',
    ink: '#eef3ea', paper: '#0f2a2a', house: '#d9c9a3', lamp: '255,222,150', line: '238,243,234',
  },
  day: {
    ground: '#d9d6ae', SCRUB: '#b3c48d', FOREST: '#7ba274', deep: '#5b8760', WATER: '#5f9fc0', TRAIL: '#a07d4b', ROAD: '#6d7476', VILLAGE: '#c9b48f',
    outside: 'rgba(240,238,225,0.38)', fence: '#3c3526', tree: '#4f7a55', treeLight: '#94b885',
    ink: '#14302c', paper: '#f7f6ec', house: '#8b5e45', lamp: '255,246,190', line: '20,48,44',
  },
};

export function newCanvas(width, height) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));

/** Blow a small grid up smoothly; returns one 0..255 value per picture pixel (red channel). */
function enlarge(world, valueAt, width, height) {
  const small = newCanvas(world.cols, world.rows);
  const g = small.getContext('2d');
  const image = g.createImageData(world.cols, world.rows);
  for (let i = 0; i < world.terrain.length; i += 1) {
    const v = valueAt(i) * 255;
    image.data.set([v, v, v, 255], i * 4);
  }
  g.putImageData(image, 0, 0);
  const big = newCanvas(width, height).getContext('2d', { willReadFrequently: true });
  big.imageSmoothingQuality = 'medium';
  big.drawImage(small, 0, 0, width, height);
  return big.getImageData(0, 0, width, height).data;
}

export function paintTerrain(world, look) {
  const width = world.cols * PX;
  const height = world.rows * PX;
  const canvas = newCanvas(width, height);
  const g = canvas.getContext('2d');
  const image = g.createImageData(width, height);
  const out = image.data;
  const base = rgb(look.ground);
  for (let i = 0; i < out.length; i += 4) { out[i] = base[0]; out[i + 1] = base[1]; out[i + 2] = base[2]; out[i + 3] = 255; }

  // Each kind of ground: enlarge its yes/no grid smoothly, then cut at `edge`
  // so blocks turn into curved shapes. A higher edge makes thin things thinner.
  const layer = (names, colour, edge) => {
    const ids = names.map((n) => world.terrain_names.indexOf(n));
    const mask = enlarge(world, (i) => (ids.includes(world.terrain[i]) ? 1 : 0), width, height);
    const c = rgb(colour);
    for (let i = 0; i < out.length; i += 4) {
      const a = Math.min(1, Math.max(0, (mask[i] / 255 - edge) * 9 + 0.5));
      if (a > 0) for (let k = 0; k < 3; k += 1) out[i + k] += (c[k] - out[i + k]) * a;
    }
  };
  layer(['SCRUB', 'FOREST', 'TRAIL'], look.SCRUB, 0.5);
  layer(['FOREST'], look.FOREST, 0.42);
  // Thicker tree cover is drawn deeper: that is where heat cameras struggle.
  const canopy = enlarge(world, (i) => world.canopy[i], width, height);
  const deep = rgb(look.deep);
  for (let i = 0; i < out.length; i += 4) {
    const a = Math.min(1, Math.max(0, (canopy[i] / 255 - 0.55) * 2.2)) * 0.85;
    if (a > 0) for (let k = 0; k < 3; k += 1) out[i + k] += (deep[k] - out[i + k]) * a;
  }
  layer(['WATER'], look.WATER, 0.45);
  layer(['TRAIL'], look.TRAIL, 0.72);
  layer(['ROAD'], look.ROAD, 0.66);
  layer(['VILLAGE'], look.VILLAGE, 0.4);

  // The fence is the edge of the reserve, left open at the gaps.
  const inside = enlarge(world, (i) => world.inside[i], width, height);
  const fence = rgb(look.fence);
  const perPixel = world.cell_m / PX;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const i = (y * width + x) * 4;
      const v = inside[i] / 255;
      const a = Math.max(0, 1 - Math.abs(v - 0.5) * 7);
      if (a <= 0) continue;
      const open = world.fence_gaps.some(([gx, gy]) => Math.hypot(gx - x * perPixel, gy - y * perPixel) < world.gap_radius * 0.7);
      if (!open) for (let k = 0; k < 3; k += 1) out[i + k] += (fence[k] - out[i + k]) * a * 0.9;
    }
  }
  g.putImageData(image, 0, 0);

  // Veil everything outside the reserve a little.
  const veil = newCanvas(width, height);
  const v = veil.getContext('2d');
  const veilImage = v.createImageData(width, height);
  const [r, gr, b, alpha] = look.outside.match(/[\d.]+/g).map(Number);
  for (let i = 0; i < out.length; i += 4) veilImage.data.set([r, gr, b, (1 - inside[i] / 255) * alpha * 255], i);
  v.putImageData(veilImage, 0, 0);
  g.drawImage(veil, 0, 0);

  // Fade the outer rim, so the map has no hard edge.
  g.globalCompositeOperation = 'destination-out';
  const rim = 5 * PX;
  for (const [x0, y0, x1, y1] of [[0, 0, rim, 0], [width, 0, width - rim, 0], [0, 0, 0, rim], [0, height, 0, height - rim]]) {
    const fade = g.createLinearGradient(x0, y0, x1, y1);
    fade.addColorStop(0, 'rgba(0,0,0,1)');
    fade.addColorStop(1, 'rgba(0,0,0,0)');
    g.fillStyle = fade;
    g.fillRect(0, 0, width, height);
  }
  return canvas;
}

/** The probability map as a soft orange glow. Fainter when the AI is unsure. */
export function paintGlow(bytes, rows, cols, peak) {
  const strength = Math.min(1, Math.max(0.5, Math.sqrt(peak / 0.02)));
  const small = newCanvas(cols, rows);
  const g = small.getContext('2d');
  const image = g.createImageData(cols, rows);
  bytes.forEach((byte, i) => {
    const v = Math.sqrt(byte / 255); // lift the faint outer area so it can be seen
    image.data.set([255, 120 + 70 * v, 30 + 40 * v, v < 0.1 ? 0 : (30 + 190 * v) * strength], i * 4);
  });
  g.putImageData(image, 0, 0);
  // Enlarge and blur, so no squares show when zoomed in.
  const big = newCanvas(cols * 16, rows * 16);
  const h = big.getContext('2d');
  h.imageSmoothingQuality = 'high';
  h.filter = 'blur(9px)';
  h.drawImage(small, 0, 0, big.width, big.height);
  return big;
}
