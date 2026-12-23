// The replay clock. It updates about 14 times a second to stay light on slow laptops.
import { useEffect, useState } from 'react';
import { DEFAULT_SPEED, TAKEOFF_SPEED, TAKEOFF_UNTIL_S } from '../config.js';

const TICK_MS = 70;

export default function usePlayback(start, end, first, autoplay) {
  const [t, setT] = useState(first);
  const [playing, setPlaying] = useState(autoplay);
  const [speed, setSpeed] = useState(DEFAULT_SPEED);

  useEffect(() => {
    if (!playing) return undefined;
    let last = performance.now();
    const timer = setInterval(() => {
      const now = performance.now();
      const passed = Math.min(now - last, 500) / 1000;
      last = now;
      // Take-off lasts under a minute, so it plays slower or nobody would see it.
      setT((old) => Math.min(end, old + passed * (old < TAKEOFF_UNTIL_S ? Math.min(speed, TAKEOFF_SPEED) : speed)));
    }, TICK_MS);
    return () => clearInterval(timer);
  }, [playing, speed, end]);

  useEffect(() => { if (t >= end) setPlaying(false); }, [t, end]);

  const toggle = () => {
    if (!playing && t >= end) setT(start); // play again from the beginning
    setPlaying(!playing);
  };
  return { t, seek: setT, playing, toggle, speed, setSpeed, slow: t < TAKEOFF_UNTIL_S };
}
