// Decoding the probability map and reading the terrain grid.

/** Turn the base64 text back into one byte (0..255) per block, row by row. */
export function decodeMap(map) {
  const text = atob(map.data);
  if (text.length !== map.rows * map.cols) throw new Error('probability map has the wrong size');
  return Uint8Array.from(text, (ch) => ch.charCodeAt(0));
}

/** Index of the map cell holding the point (x, y). y grows downward. */
export function cellIndex(world, x, y) {
  const col = Math.min(world.cols - 1, Math.max(0, Math.floor(x / world.cell_m)));
  const row = Math.min(world.rows - 1, Math.max(0, Math.floor(y / world.cell_m)));
  return row * world.cols + col;
}

/** Is there a cell of this terrain whose centre is within `reach` metres? */
export function terrainNear(world, x, y, name, reach) {
  const wanted = world.terrain_names.indexOf(name);
  const size = world.cell_m;
  for (let dy = -reach; dy <= reach; dy += size) {
    for (let dx = -reach; dx <= reach; dx += size) {
      if (Math.hypot(dx, dy) <= reach && world.terrain[cellIndex(world, x + dx, y + dy)] === wanted) return true;
    }
  }
  return false;
}

/** Fence pieces as [x1, y1, x2, y2], leaving the gaps open. */
export function fenceSegments(world) {
  const { rows, cols, cell_m: size, inside } = world;
  const open = (x, y) => world.fence_gaps.some(([gx, gy]) => Math.hypot(gx - x, gy - y) <= world.gap_radius);
  const out = [];
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < cols; c += 1) {
      const here = inside[r * cols + c];
      if (c + 1 < cols && inside[r * cols + c + 1] !== here) {
        const x = (c + 1) * size;
        if (!open(x, (r + 0.5) * size)) out.push([x, r * size, x, (r + 1) * size]);
      }
      if (r + 1 < rows && inside[(r + 1) * cols + c] !== here) {
        const y = (r + 1) * size;
        if (!open((c + 0.5) * size, y)) out.push([c * size, y, (c + 1) * size, y]);
      }
    }
  }
  return out;
}
