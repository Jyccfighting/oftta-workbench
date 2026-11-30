import { api } from '../api/client.js';

const { reactive } = Vue;
export const active = status => ['running', 'pausing'].includes(status);
export const controllable = status => ['ready', 'running', 'pausing', 'paused'].includes(status);
export const statusText = {
  ready: '待运行', running: '运行中', pausing: '正在结束当前批', paused: '已暂停',
  completed: '已完成', stopped: '已结束', interrupted: '已中断', failed: '失败',
};

export function createSession() {
  const state = reactive({ id: '', run: null, timeline: [], busy: false, error: '' });
  let pending = null;

  function refresh() {
    if (!state.id) return;
    if (pending?.id === state.id) return pending.promise;
    const id = state.id;
    const after = state.timeline.length;
    const request = { id };
    pending = request;
    request.promise = api.read(id, after).then(snapshot => {
      if (state.id === id && state.timeline.length === after) {
        state.run = snapshot.run;
        state.timeline.push(...snapshot.timeline);
      }
    }).catch(error => {
      if (state.id === id) state.error = error.message;
    }).finally(() => {
      if (pending === request) pending = null;
    });
    return request.promise;
  }

  async function open(id) {
    if (state.id !== id) {
      state.id = id;
      state.run = null;
      state.timeline = [];
    }
    await refresh();
  }

  async function control(action, config) {
    if (state.busy) return;
    state.busy = true;
    state.error = '';
    try {
      if (config) {
        const run = await api.create(config);
        await open(run.id);
      }
      if (state.id) {
        await refresh();
        await api.control(state.id, action);
        await refresh();
      }
    } catch (error) {
      state.error = error.message;
    } finally {
      state.busy = false;
    }
  }

  return { state, open, refresh, control };
}
