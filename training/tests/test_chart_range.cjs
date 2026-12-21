const {test} = require('node:test');
const assert = require('node:assert/strict');
const {selectRange} = require('../chess_tiny/dashboard/chart-range.js');

test('defaults to the most recent 50M for both metrics', () => {
  const points = [1e6, 50e6, 51e6, 75e6, 100e6].map(positions_trained => ({
    positions_trained, train_loss: 5, training: {move_accuracy: .2}
  }));
  const range = selectRange(points);
  assert.equal(range.minX, 50e6);
  assert.equal(range.maxX, 100e6);
  assert.deepEqual(range.series.map(p => p.positions_trained), [50e6, 51e6, 75e6, 100e6]);
  assert.ok(range.series.every(p => p.train_loss === 5 && p.training.move_accuracy === .2));
});

test('supports 10M, 100M, and all history without mutating the input', () => {
  const points = [1e6, 50e6, 95e6, 100e6].map(positions_trained => ({positions_trained}));
  assert.deepEqual(selectRange(points, '10000000').series, points.slice(2));
  assert.deepEqual(selectRange(points, '100000000').series, points);
  assert.deepEqual(selectRange(points, 'all').series, points);
  assert.equal(points.length, 4);
});

test('tracks the newest progress and handles short or empty runs', () => {
  assert.deepEqual(selectRange([], '50000000', 15e6), {series: [], minX: 0, maxX: 15e6});
  const range = selectRange([{positions_trained: 80e6}, {positions_trained: 100e6}], '50000000', 140e6);
  assert.equal(range.minX, 90e6);
  assert.equal(range.maxX, 140e6);
  assert.deepEqual(range.series, [{positions_trained: 100e6}]);
  assert.equal(selectRange([{positions_trained: NaN}], 'invalid', 100e6).minX, 50e6);
});

test('every chart range skips the first million positions after a restart', () => {
  const points = [0, 0.5e6, 1e6, 1.2e6, 2e6].map(positions_trained => ({positions_trained}));
  for (const option of ['10000000', '50000000', '100000000', 'all']) {
    const range = selectRange(points, option, 2e6, 1e6);
    assert.deepEqual(range.series, points.slice(3));
    assert.equal(range.minX, 1e6);
  }
  assert.deepEqual(selectRange(points.slice(0, 2), '50000000', 0.5e6, 1e6).series, []);
});
