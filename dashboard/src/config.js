// The numbers an officer or developer may want to change, in one place.

// village_risk = chance the tiger is near people within 25 minutes (0 to 1).
export const VILLAGE_CALM_BELOW = 0.15; // under this: calm
export const VILLAGE_CAUTION_UP_TO = 0.4; // up to this: caution, above: warning
export const VILLAGE_WINDOW_MIN = 25;

export const SPEEDS = [10, 30, 60, 120, 300];
export const DEFAULT_SPEED = 30;
export const TAKEOFF_SPEED = 6; // slower until the drones have left the pads
export const TAKEOFF_UNTIL_S = 60;

export const WIDE_AREA_M = 1000; // a likely distance above this means "position unclear"
export const FULL_BATTERY_MIN = 30; // one full battery (assumed, see sim/config.py)
