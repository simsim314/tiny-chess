(function (root) {
  const options = new Set(['10000000', '50000000', '100000000', 'all']);

  function selectRange(series, selected = '50000000', latestPosition = 0, excludeThrough = null) {
    const choice = options.has(selected) ? selected : '50000000';
    const points = series.filter(point => Number.isFinite(point.positions_trained));
    const maxX = points.reduce((end, point) => Math.max(end, point.positions_trained),
      Number.isFinite(latestPosition) ? Math.max(0, latestPosition) : 0);
    const start = choice === 'all' ? 0 : Math.max(0, maxX - Number(choice));
    const minX = Math.min(maxX, Math.max(start, excludeThrough ?? 0));
    return { series: points.filter(point => point.positions_trained >= minX &&
      (excludeThrough === null || point.positions_trained > excludeThrough)), minX, maxX };
  }

  const api = { selectRange };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.ChessChartRange = api;
})(globalThis);
