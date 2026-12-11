export const COLORS = {
  ERM: '#526177', OFTTA: '#2447eb', BN: '#a75400', T3A: '#116e5b', TENT: '#9a2aaa',
  PL: '#a93a4a', SHOT: '#497b13', SAR: '#496be0', TAST: '#c35327', 'TAST-BN': '#6c46ab',
  'OFTTA-TEMPORAL': '#005a84', 'OFTTA-FAULT': '#a22465',
  'OFTTA-GRAPH': '#247c40', 'OFTTA-ORIENTATION': '#8b5600',
};

export const percent = value => value == null ? '—' : (100 * value).toFixed(2) + '%';
export const millis = value => value == null ? '—' : value.toFixed(1) + ' ms';
export const dateText = value => new Date(value).toLocaleString('zh-CN', { hour12: false });
export const label = (dataset, index) => dataset?.activities[index] ?? '—';
