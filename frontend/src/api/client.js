async function request(path, options) {
  const response = await fetch('/api' + path, options);
  const data = await response.json();
  if (!response.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.map(item => item.msg).join('；') : data.detail;
    throw new Error(detail || '请求失败');
  }
  return data;
}

const post = (path, body) => request(path, {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: body === undefined ? undefined : JSON.stringify(body),
});

export const api = {
  catalog: () => request('/catalog'),
  distribution: (dataset, target) => request('/data/' + dataset + '?target=' + target),
  paper: (dataset, target) => request('/paper/' + dataset + '/' + target),
  create: config => post('/runs', config),
  read: (id, after) => request('/runs/' + id + '?after=' + after),
  adaptation: (id, number, signal) => request('/runs/' + id + '/batches/' + number + '/adaptation', { signal }),
  control: (id, action) => post('/runs/' + id + '/' + action),
  sharedErrors: (id, options, algorithms) => {
    const query = new URLSearchParams(options);
    for (const name of algorithms) query.append('algorithm', name);
    return request('/runs/' + id + '/shared-errors?' + query);
  },
  history: () => request('/runs'),
};
