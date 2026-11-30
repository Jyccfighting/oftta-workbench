import { api } from '../api/client.js';
import { dateText } from '../components/format.js';
import { statusText } from '../state/session.js';

const { ref, onMounted } = Vue;

export const HistoryPage = {
  props: ['catalog'],
  emits: ['open-run'],
  setup() {
    const rows = ref([]);
    const loading = ref(false);
    const error = ref('');
    async function refresh() {
      loading.value = true;
      error.value = '';
      try { rows.value = await api.history(); } catch (e) { error.value = e.message; }
      finally { loading.value = false; }
    }
    onMounted(refresh);
    return { rows, loading, error, refresh, statusText, dateText };
  },
  template: `
    <p v-if="error" class="notice" role="alert">{{error}}</p>
    <section class="panel history-panel">
      <div class="panel-title"><h1>实验记录</h1><button type="button" :disabled="loading" @click="refresh">刷新</button></div>
      <div v-if="rows.length" class="scroll"><table>
        <thead><tr><th>开始时间</th><th>数据集 / 目标</th><th>算法</th><th>状态</th><th>窗口</th><th>操作</th></tr></thead>
        <tbody><tr v-for="row in rows" :key="row.id"><td>{{dateText(row.created)}}<br><small>{{row.id.slice(0,8)}}</small></td>
          <td>{{catalog.datasets[row.config.dataset].title}} / {{row.config.target}}</td>
          <td>{{[...new Set(['ERM',...row.config.algorithms])].join(' · ')}}</td>
          <td><span class="status" :data-status="row.status"><i></i>{{statusText[row.status]}}</span></td>
          <td>{{row.processed}} / {{row.total}}</td>
          <td><div class="row-actions"><button type="button" @click="$emit('open-run',row.id)">打开</button><a class="text-link" :href="'/api/runs/'+row.id+'/export'">导出 JSON</a></div></td>
        </tr></tbody>
      </table></div>
      <p v-else class="placeholder">{{loading?'正在加载…':'暂无实验记录'}}</p>
    </section>
  `,
};
