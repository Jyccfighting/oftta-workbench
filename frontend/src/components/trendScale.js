const FULL_RANGE = { start: 0, end: 100, step: 25 };

export function trendRange(rows, methods, metric, previous) {
  let min = Infinity;
  let max = -Infinity;
  for (const row of rows) {
    for (const name of methods) {
      const value = row.methods[name]?.[metric];
      if (!Number.isFinite(value)) continue;
      min = Math.min(min, 100 * value);
      max = Math.max(max, 100 * value);
    }
  }
  if (!Number.isFinite(min)) return FULL_RANGE;
  if (previous && min >= previous.start - 1e-8 && max <= previous.end + 1e-8) return previous;

  const padding = Math.max(.25, (max - min) * .08);
  const low = Math.max(0, Math.min(min - padding, previous?.start ?? 100));
  const high = Math.min(100, Math.max(max + padding, previous?.end ?? 0));
  const rawStep = (high - low) / 5;
  const unit = 10 ** Math.floor(Math.log10(rawStep));
  const step = [1, 2, 2.5, 5, 10].find(size => size * unit >= rawStep) * unit;
  return { start: Math.max(0, Math.floor(low / step) * step),
    end: Math.min(100, Math.ceil(high / step) * step), step };
}

export { FULL_RANGE };
