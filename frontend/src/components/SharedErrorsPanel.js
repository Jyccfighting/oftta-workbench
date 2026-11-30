import { api } from '../api/client.js';
import { label, percent } from './format.js';

const { computed, ref, shallowRef, watch } = Vue;
const PAGE_SIZE = 12;

export const SharedErrorsPanel = {
  props: ['run', 'dataset'],
  setup(props) {
    const algorithms = computed(() => Object.keys(props.run.metrics));
    const selected = ref([...algorithms.value]);
    const mode = ref('any');
    const scope = ref(null);
    const page = ref(0);
    const report = shallowRef(null);
    const error = ref('');
    const loading = ref(false);

    function selectScope(activity, predicted = null) {
      page.value = 0;
      scope.value = scope.value?.activity === activity && scope.value?.predicted === predicted
        ? null : { activity, predicted };
    }

    function clearScope() {
      scope.value = null;
      page.value = 0;
    }

    function selectAlgorithms(methods) {
      selected.value = methods;
      clearScope();
    }

    watch([() => props.run.batches, selected, mode, scope, page],
      async ([, methods, kind, filter, pageIndex], [, previousMethods] = [], onCleanup) => {
        let current = true;
        onCleanup(() => { current = false; });
        error.value = '';
        if (methods !== previousMethods) report.value = null;
        loading.value = methods.length >= 2;
        if (!loading.value) return;
        const options = { mode: kind, offset: pageIndex * PAGE_SIZE, limit: PAGE_SIZE };
        if (filter) options.activity = filter.activity;
        if (filter?.predicted != null) options.predicted = filter.predicted;
        try {
          const result = await api.sharedErrors(props.run.id, options, methods);
          if (current) report.value = result;
        } catch (exc) {
          if (current) error.value = exc.message;
        } finally {
          if (current) loading.value = false;
        }
      }, { immediate: true });

    return { algorithms, selected, mode, scope, page, report, error, loading, selectScope, clearScope, selectAlgorithms,
      label, percent, pageSize: PAGE_SIZE };
  },
  template: `
    <section class="panel top-gap shared-errors" :aria-busy="loading">
      <div class="panel-title wrap">
        <div class="title-group"><h2>共性错误</h2><span v-if="report" class="context-label">{{report.methods.length}} 种算法 · {{report.processed}} 个已处理窗口</span></div>
        <div class="panel-filters">
          <label class="panel-filter"><span>筛选</span>
            <select aria-label="误判筛选" v-model="mode" @change="clearScope">
              <option value="any">同时判错</option><option value="same">判成同一错误类别</option>
            </select>
          </label>
        </div>
      </div>
      <fieldset class="error-methods">
        <legend>参与比较的算法</legend>
        <div class="error-method-options">
          <label v-for="name in algorithms" :key="name" class="algo-option">
            <input type="checkbox" :value="name" v-model="selected" @change="clearScope"><span>{{name}}</span>
          </label>
          <button type="button" class="quiet" :disabled="selected.length===algorithms.length" @click="selectAlgorithms([...algorithms])">全选</button>
          <button type="button" class="quiet" :disabled="!selected.length" @click="selectAlgorithms([])">清空</button>
        </div>
      </fieldset>
      <p v-if="error" class="notice" role="alert">{{error}}</p>
      <p v-else-if="selected.length<2" class="placeholder">至少选择两种算法</p>
      <p v-else-if="!report" class="placeholder">正在统计错例…</p>
      <template v-else>
        <dl class="error-totals">
          <div><dt>所选算法均判错</dt><dd>{{report.shared}} <small>{{percent(report.shared / (report.processed || 1))}}</small></dd></div>
          <div><dt>判成同一错误类别</dt><dd>{{report.same_label}}</dd></div>
          <div><dt>判成不同错误类别</dt><dd>{{report.shared - report.same_label}}</dd></div>
        </dl>
        <div v-if="report.by_activity.length" class="error-breakdown">
          <div>
            <h3>按真实活动</h3>
            <div class="error-group-list">
              <button v-for="item in report.by_activity" :key="item.activity"
                :aria-pressed="scope?.activity===item.activity && scope.predicted===null" @click="selectScope(item.activity)">
                <span>{{label(dataset,item.activity)}}</span>
                <meter :value="item.rate" min="0" max="1" :aria-label="label(dataset,item.activity)+'的共错窗口占比'"></meter>
                <strong>{{item.windows}} / {{item.total}}</strong>
              </button>
            </div>
          </div>
          <div>
            <h3>共同误判方向</h3>
            <div v-if="report.by_direction.length" class="error-group-list">
              <button v-for="item in report.by_direction" :key="item.truth+':'+item.predicted"
                :aria-pressed="scope?.activity===item.truth && scope.predicted===item.predicted"
                @click="selectScope(item.truth,item.predicted)">
                <span>{{label(dataset,item.truth)}} → {{label(dataset,item.predicted)}}</span><strong>{{item.windows}} 窗口</strong>
              </button>
            </div>
            <p v-else class="placeholder">暂无共同误判方向</p>
          </div>
        </div>
        <div class="panel-title wrap error-detail-title">
          <div class="title-group"><h3>错例明细</h3><span class="context-label">{{report.matched}} 个窗口</span></div>
          <button v-if="scope" type="button" class="quiet" @click="clearScope">
            清除筛选 · {{label(dataset,scope.activity)}}<template v-if="scope.predicted!=null"> → {{label(dataset,scope.predicted)}}</template>
          </button>
        </div>
        <div v-if="report.windows.length" class="scroll">
          <table class="error-table">
            <thead><tr><th>窗口</th><th>批次</th><th>真实活动</th><th>判错算法</th><th>同向误判</th><th v-for="name in report.methods" :key="name">{{name}}</th></tr></thead>
            <tbody><tr v-for="item in report.windows" :key="item.index">
              <th>#{{item.index}}</th><td>{{item.batch}}</td><td>{{label(dataset,item.truth)}}</td><td>{{item.errors}} / {{report.methods.length}}</td>
              <td>{{Object.entries(item.agreement).map(([value,n])=>label(dataset,value)+' ('+n+')').join('、') || '—'}}</td>
              <td v-for="name in report.methods" :key="name"
                :class="item.predictions[name]===item.truth ? 'correct' : 'incorrect'">
                {{label(dataset,item.predictions[name])}}
              </td>
            </tr></tbody>
          </table>
        </div>
        <p v-else class="placeholder">暂无符合条件的错例</p>
        <div v-if="report.matched>pageSize" class="pager error-pager">
          <button :disabled="!page || loading" @click="page--">上一页</button>
          <span>{{page+1}} / {{Math.ceil(report.matched/pageSize)}}</span>
          <button :disabled="(page+1)*pageSize>=report.matched || loading" @click="page++">下一页</button>
        </div>
      </template>
    </section>
  `,
};
