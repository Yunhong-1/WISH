/* Round each interior survival drop symmetrically. Its area on the left and right
   of the event cancels, preserving the model's exact step-function RMST. */
function smoothSurvivalSegments(curve, horizon) {
  const events = [];
  const boundaries = new Set([0, horizon]);
  for (let i = 1; i < curve.time_months.length; i++) {
    const t = curve.time_months[i];
    const drop = curve.survival[i] - curve.survival[i - 1];
    const halfWidth = Math.min(2, t, horizon - t);
    if (!drop || halfWidth <= 0) continue;
    events.push({start:t - halfWidth, end:t + halfWidth, drop});
    boundaries.add(t - halfWidth);
    boundaries.add(t + halfWidth);
  }
  function valueAt(t) {
    let value = curve.survival[0], slope = 0;
    for (const {start,end,drop} of events) {
      if (t <= start) continue;
      if (t >= end) {
        value += drop;
      } else {
        const u = (t - start) / (end - start);
        value += drop * u * u * (3 - 2 * u);
        slope += drop * 6 * u * (1 - u) / (end - start);
      }
    }
    return {value,slope};
  }
  const times = [...boundaries].sort((a,b) => a - b);
  const points = times.map(valueAt);
  return times.slice(1).map((to,i) => {
    const from = times[i], third = (to - from) / 3, a = points[i], b = points[i+1];
    return {from,to,controls:[a.value, a.value + third*a.slope, b.value - third*b.slope, b.value]};
  });
}
