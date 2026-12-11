import { api } from '../api/client.js';
import { ConfusionTable } from '../components/ConfusionTable.js';
import { SharedErrorsPanel } from '../components/SharedErrorsPanel.js';
import { COLORS, dateText, millis, percent } from '../components/format.js';

const { computed, ref, onMounted, watch } = Vue;
const referenceColumns = [
  { label: '论文准确率', source: 'paper', metric: 'accuracy' },
  { label: '论文宏 F1', source: 'paper', metric: 'macro_f1' },
  { label: '本机准确率', source: 'local', metric: 'accuracy' },
  { label: '本机宏 F1', source: 'local', metric: 'macro_f1' },
];

export const ComparePage = {
  props: ['catalog', 'session'],
  components: { ConfusionTable, SharedErrorsPanel },
  setup(props) {
    const history = ref([]);
    const paper = ref({});
    const paperError = ref('');
    const error = ref('');
    const matrixMethod = ref('OFTTA');
    const run = computed(() => props.session.state.run);
    const spec = computed(() => props.catalog.datasets[run.value?.config.dataset || 'uci']);
    const methods = computed(() => Object.keys(run.value?.metrics || {}));
    const reference = computed(() => methods.value.length ? methods.value : props.catalog.algorithms);
    const referenceRows = computed(() => {
      const sources = {
        paper: paper.value,
        local: run.value?.status === 'completed' ? run.value.metrics : {},
      };
      const rows = reference.value.map(name => ({
        name,
        values: referenceColumns.map(col => sources[col.source][name]?.[col.metric]),
      }));
      const leaders = referenceColumns.map((_, index) => [...new Set(rows
        .map(row => row.values[index]).filter(Number.isFinite)
        .sort((a, b) => b - a).map(percent))].slice(0, 2));
      return rows.map(({ name, values }) => ({
        name,
        cells: values.map((value, index) => {
          const text = percent(value);
          const rank = leaders[index].indexOf(text);
          return { text, rank };
        }),
      }));
    });
    const statusNote = computed(() => run.value?.status === 'completed' ? '全部窗口' : '已完成批次');

    onMounted(async () => {
      try { history.value = await api.history(); } catch (e) { error.value = e.message; }
    });

    let version = 0;
    watch([() => run.value?.config.dataset || 'uci', () => run.value?.config.target || '0'], async ([dataset, target]) => {
      const request = ++version;
      paper.value = {};
      paperError.value = '';
      try {
        const value = await api.paper(dataset, target);
        if (request === version) paper.value = value;
      } catch (e) {
        if (request === version) paperError.value = e.message;
      }
    }, { immediate: true });

    watch(methods, names => {
      if (names.length && !names.includes(matrixMethod.value)) matrixMethod.value = names.at(-1);
    });

    function delta(value, baseline) {
      const points = (value - baseline) * 100;
      return (points > 0 ? '+' : '') + points.toFixed(2) + ' pp';
    }

    return { history, run, spec, methods, referenceColumns, referenceRows, paper, paperError, error, matrixMethod, statusNote,
      COLORS, dateText, millis, percent, delta };
  },
  template: `
    <h1 class="sr-only">算法对照</h1>
    <p v-if="error" class="notice" role="alert">{{error}}</p>
    <section class="panel">
      <div class="panel-title wrap">
        <div class="title-group"><h2>实测指标</h2><span v-if="run" class="context-label">{{spec.title}} / {{run.config.target}} · {{statusNote}} {{run.processed}} / {{run.total}}</span></div>
        <label class="panel-filter"><span>实验</span>
          <select :value="run?.id || ''" @change="$event.target.value && session.open($event.target.value)">
            <option value="" disabled>选择实验记录</option>
            <option v-if="run && !history.some(item=>item.id===run.id)" :value="run.id">当前实验</option>
            <option v-for="item in history" :key="item.id" :value="item.id">{{catalog.datasets[item.config.dataset].title}} / {{item.config.target}} · {{dateText(item.created)}} · {{item.id.slice(0,6)}}</option>
          </select>
        </label>
      </div>
      <div v-if="methods.length" class="scroll"><table class="comparison"><thead><tr><th>算法</th><th>准确率</th><th>相对 ERM</th><th>宏 F1</th><th>纠正 / 退化</th><th>累积推理耗时</th></tr></thead>
        <tbody><tr v-for="name in methods" :key="name"><th :style="{color:COLORS[name]}">{{name}}</th>
          <td><div class="table-bar"><span :style="{width:percent(run.metrics[name].accuracy), background:COLORS[name]}"></span></div>{{percent(run.metrics[name].accuracy)}}</td>
          <td>{{delta(run.metrics[name].accuracy, run.metrics.ERM.accuracy)}}</td><td>{{percent(run.metrics[name].macro_f1)}}</td>
          <td>{{run.metrics[name].corrected}} / {{run.metrics[name].regressed}}</td><td>{{millis(run.metrics[name].total_ms)}}</td>
        </tr></tbody></table>
      </div>
      <p v-else class="placeholder">暂无实测指标</p>
    </section>

    <shared-errors-panel v-if="run && methods.length >= 2" :key="run.id" :run="run" :dataset="spec"/>

    <section v-if="run?.metrics[matrixMethod]" class="panel top-gap">
      <div class="panel-title"><h2>混淆矩阵</h2>
        <label class="panel-filter"><span>算法</span><select v-model="matrixMethod"><option v-for="name in methods" :key="name">{{name}}</option></select></label>
      </div>
      <confusion-table :matrix="run.metrics[matrixMethod].confusion" :labels="spec.activities"/>
    </section>

    <section class="panel top-gap">
      <div class="panel-title title-group"><h2>论文参考</h2><span class="context-label">表 4、5 · {{spec.title}} / {{run?.config.target || '0'}}</span></div>
      <p v-if="run?.config.algorithms.includes('OFTTA-ORIENTATION') || (run?.config.stream_fault && run.config.stream_fault !== 'none')" class="notice">
        当前实验使用模拟故障或留出校准段。论文数值仅作参考，请在实测指标里比较同一批窗口。
      </p>
      <p v-if="paperError" class="notice" role="alert">{{paperError}}</p>
      <div v-else-if="Object.keys(paper).length" class="scroll"><table><thead><tr><th>算法</th><th v-for="column in referenceColumns" :key="column.label">{{column.label}}</th></tr></thead>
        <tbody><tr v-for="row in referenceRows" :key="row.name">
          <th>{{row.name}}</th>
          <td v-for="(cell, i) in row.cells" :key="i"
            :class="{'reference-best':cell.rank===0, 'reference-runner-up':cell.rank===1}">{{cell.text}}</td>
        </tr></tbody></table>
      </div>
    </section>
  `,
};
