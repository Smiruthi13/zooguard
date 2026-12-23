// The map. Leaflet handles dragging, zooming and flying the camera on a flat grid
// in metres (no online tiles). We draw everything ourselves on one canvas.
import { useEffect, useMemo, useRef } from 'react';
import L from 'leaflet';
import { decodeMap } from '../logic/map.js';
import { drawScene } from './scene.js';
import { LOOK, paintGlow, paintTerrain } from './terrain.js';

const CLOSEST = Math.log2(3.2); // 3.2 pixels per metre: pads and trees are clear

export default function SwarmMap({ world, scene, camera, padding, look = 'dusk', interactive = true, reduced, onUserMove, onSelect, controls }) {
  const box = useRef(null);
  const canvas = useRef(null);
  const live = useRef({});
  const terrain = useMemo(() => paintTerrain(world, LOOK[look]), [world, look]);
  const glow = useMemo(() => (scene.ai
    ? paintGlow(decodeMap(scene.ai.map), scene.ai.map.rows, scene.ai.map.cols, scene.ai.map.max) : null), [scene.ai]);
  Object.assign(live.current, { scene: { ...scene, world, terrain, glow, look: LOOK[look] }, camera, padding, reduced, onUserMove, onSelect });

  useEffect(() => {
    const s = live.current;
    const map = L.map(box.current, {
      crs: L.CRS.Simple, zoomSnap: 0, zoomAnimation: false, fadeAnimation: false, zoomControl: false, attributionControl: false,
      wheelPxPerZoomLevel: 140, minZoom: -6, maxZoom: CLOSEST, bounceAtZoomLimits: false,
      dragging: interactive, scrollWheelZoom: interactive, touchZoom: interactive, doubleClickZoom: false, boxZoom: false, keyboard: interactive,
    });
    s.map = map;
    map.setView([-world.height / 2, world.width / 2], -2, { animate: false });

    s.draw = () => {
      const { width, height } = box.current.getBoundingClientRect();
      const sharp = Math.min(2, window.devicePixelRatio || 1);
      const c = canvas.current;
      if (c.width !== Math.round(width * sharp) || c.height !== Math.round(height * sharp)) {
        c.width = Math.round(width * sharp);
        c.height = Math.round(height * sharp);
      }
      const g = c.getContext('2d');
      g.setTransform(sharp, 0, 0, sharp, 0, 0);
      const view = {
        width, height, scale: 2 ** map.getZoom(),
        project: (x, y) => map.latLngToContainerPoint([-y, x]),
        unproject: (px, py) => { const q = map.containerPointToLatLng([px, py]); return { x: q.lng, y: -q.lat }; },
      };
      s.badges = drawScene(g, view, s.scene);
    };
    // Draw at most once per screen refresh, however many things changed.
    s.later = () => {
      if (s.waiting) return;
      s.waiting = requestAnimationFrame(() => { s.waiting = 0; s.draw(); });
    };
    s.look = (instant) => {
      const [x0, y0, x1, y1] = s.camera.bounds;
      const pad = s.padding ?? { left: 0, top: 0, right: 0, bottom: 0 };
      const size = map.getSize();
      const w = Math.max(80, size.x - pad.left - pad.right);
      const h = Math.max(80, size.y - pad.top - pad.bottom);
      const zoom = Math.min(CLOSEST, Math.log2(Math.min(w / (x1 - x0), h / (y1 - y0))));
      const metres = 1 / 2 ** zoom;
      // Shift the centre so the subject sits in the part not covered by panels.
      const x = (x0 + x1) / 2 + ((pad.right - pad.left) / 2) * metres;
      const y = (y0 + y1) / 2 + ((pad.bottom - pad.top) / 2) * metres;
      map.stop();
      if (s.camera.cover) {
        const z = Math.log2(Math.max(size.x / world.width, size.y / world.height));
        map.setView([-(size.y / 2 - pad.top) / 2 ** z, world.width / 2], z, { animate: false });
      } else if (instant || s.reduced) map.setView([-y, x], zoom, { animate: false });
      else map.flyTo([-y, x], zoom, { duration: 1.6 });
    };
    s.fit = () => {
      map.invalidateSize({ animate: false, pan: false });
      const size = map.getSize();
      map.setMinZoom(Math.log2(Math.min(size.x / world.width, size.y / world.height)) - 0.4);
      s.look(true);
      s.later();
    };
    map.on('move zoom', s.later);
    map.on('dragstart', () => s.onUserMove?.());
    const wheel = () => { if (interactive) s.onUserMove?.(); };
    box.current.addEventListener('wheel', wheel, { passive: true });
    box.current.addEventListener('touchmove', wheel, { passive: true });
    map.on('click', (e) => {
      const hit = (s.badges ?? []).map((b) => ({ ...b, d: Math.hypot(b.x - e.containerPoint.x, b.y - e.containerPoint.y) }))
        .sort((p, q) => p.d - q.d)[0];
      s.onSelect?.(hit && hit.d < 24 ? hit.id : null);
    });
    const watch = new ResizeObserver(s.fit);
    watch.observe(box.current);
    s.fit();
    document.fonts?.ready.then(s.later);
    if (controls) {
      controls.current = {
        zoom: (by) => {
          s.onUserMove?.();
          map.stop();
          const z = Math.max(map.getMinZoom(), Math.min(CLOSEST, map.getZoom() + by));
          if (s.reduced) map.setZoom(z, { animate: false }); else map.flyTo(map.getCenter(), z, { duration: 0.35 });
        },
      };
    }
    return () => { watch.disconnect(); cancelAnimationFrame(s.waiting); s.waiting = 0; map.remove(); };
  }, [world, interactive, controls]);

  useEffect(() => { live.current.later(); });

  // Fly only when the subject changed or has clearly moved, so the map stays calm.
  const flown = useRef(null);
  useEffect(() => {
    if (!camera) return;
    const old = flown.current;
    const [a, b, c, d] = camera.bounds;
    const size = Math.max(c - a, d - b);
    if (old && old.id === camera.id && old.key === camera.key) {
      const [p, q, r, u] = old.bounds;
      const moved = Math.hypot((a + c - p - r) / 2, (b + d - q - u) / 2);
      if (moved < size * 0.22 && size / Math.max(r - p, u - q) < 1.35 && size / Math.max(r - p, u - q) > 0.6) return;
    }
    live.current.look(!old);
    flown.current = camera;
  }, [camera]);

  return (
    <div ref={box} className="map" role={interactive ? 'application' : 'img'}
      aria-label={interactive ? 'Map of the reserve. Arrow keys move it, plus and minus zoom. The same information is given in words beside it.'
        : 'Map of the reserve, showing the step described in the text.'}>
      <canvas ref={canvas} />
    </div>
  );
}
