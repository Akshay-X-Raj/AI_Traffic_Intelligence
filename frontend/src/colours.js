// congestion colour from speed / free-flow (the same 0.6 threshold as the onset analysis)
export function speedColour(v, ff) {
  const r = v / ff;
  if (r >= 0.8) return "#2e9d5b";
  if (r >= 0.6) return "#d9a400";
  if (r >= 0.4) return "#e2641b";
  return "#c62828";
}
