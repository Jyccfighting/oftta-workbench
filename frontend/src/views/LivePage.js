import { AdaptationPanel } from '../components/AdaptationPanel.js';
import { SourceDataPanel } from '../components/SourceDataPanel.js';
import { TrendChart } from '../components/TrendChart.js';
import { COLORS, percent } from '../components/format.js';
import { active, controllable, statusText } from '../state/session.js';

const { computed, reactive, ref, watch } = Vue;
const orientationMethod = 'OFTTA-ORIENTATION';
const scenarioDefaults = { stream_fault: 'none', orientation_axis: 'tilt', orientation_degrees: 0 };
const form = reactive({ dataset: 'uci', target: '0', algorithms: ['OFTTA'], ...scenarioDefaults });
const presetName = ref('author');
const methodLabels = {
  'OFTTA-TEMPORAL': '时间相关归一化',
  'OFTTA-FAULT': '故障保护',
  'OFTTA-GRAPH': '跨批图纠错',
  [orientationMethod]: '佩戴方向校准',
};

export const LivePage = {
  props: ['catalog', 'session'],
  components: { AdaptationPanel, SourceDataPanel, TrendChart },
  setup(props) {
    const run = computed(() => props.session.state.run);
    const selectedSpec = computed(() => props.catalog.datasets[form.dataset]);
    const runSpec = computed(() => props.catalog.datasets[run.value?.config.dataset || form.dataset]);
    const runConfig = computed(() => run.value && {
      ...props.catalog.presets.author[run.value.config.dataset], ...scenarioDefaults, ...run.value.config,
    });
    const isActive = computed(() => active(run.value?.status));
    const methods = computed(() => [...new Set(['ERM', ...(run.value?.config.algorithms || form.algorithms)])]);
    const progress = computed(() => run.value ? run.value.processed / run.value.total : 0);
    const dirty = computed(() => runConfig.value && Object.keys(form).some(key =>
      JSON.stringify(form[key]) !== JSON.stringify(runConfig.value[key])));
    const metric = ref('accuracy');
    const scale = ref('auto');
    const oftta = computed(() => run.value?.metrics.OFTTA);
    const availableMethods = computed(() => props.catalog.algorithms.filter(
      name => name !== 'ERM' && (form.dataset === 'uci' || name !== orientationMethod)
    ));
    const orientationEnabled = computed(() => form.algorithms.includes(orientationMethod));

    function applyPreset(name) {
      presetName.value = name;
      Object.assign(form, props.catalog.presets[name][form.dataset]);
    }
    if (!Object.hasOwn(form, 'batch_size')) applyPreset('author');

    function changeDataset() {
      form.target = selectedSpec.value.domains[0];
      form.algorithms = form.algorithms.filter(name => availableMethods.value.includes(name));
      applyPreset(presetName.value);
    }
    function perform(action) {
      const startNew = !controllable(run.value?.status) || dirty.value;
      return props.session.control(action, startNew ? JSON.parse(JSON.stringify(form)) : null);
    }

    watch(() => run.value?.id, id => {
      if (!id) return;
      Object.assign(form, runConfig.value);
      const paper = props.catalog.presets.paper[form.dataset];
      presetName.value = [1, 2, 3].includes(form.seed)
        && Object.keys(paper).every(key => key === 'seed' || paper[key] === form[key]) ? 'paper' : 'author';
    }, { immediate: true });
    watch(orientationEnabled, enabled => {
      if (!enabled) form.orientation_degrees = 0;
    });

    return {
      run, selectedSpec, runSpec, isActive, methods, progress, dirty, metric, scale, oftta,
      form, statusText, COLORS, percent, changeDataset, perform, controllable, applyPreset,
      presetName, availableMethods, orientationEnabled, methodLabels,
    };
  },
  template: `
    <h1 class="sr-only">实时推理</h1>

    <div class="live-grid">
      <section class="panel setup-panel">
        <div class="panel-title"><h2>实验配置</h2></div>
        <fieldset :disabled="isActive || session.state.busy">
          <label class="field">数据集
            <select v-model="form.dataset" @change="changeDataset">
              <option v-for="(dataset,key) in catalog.datasets" :key="key" :value="key">{{dataset.title}}</option>
            </select>
          </label>
          <label class="field">目标受试者
            <select v-model="form.target"><option v-for="domain in selectedSpec.domains" :key="domain">{{domain}}</option></select>
          </label>
          <div class="field"><span>适应算法</span>
            <div class="algorithm-picker">
              <label class="algo-option locked"><input type="checkbox" checked disabled><span>ERM</span></label>
              <label v-for="name in availableMethods" :key="name" class="algo-option">
                <input type="checkbox" :value="name" v-model="form.algorithms"><span>{{methodLabels[name] || name}}</span>
              </label>
            </div>
          </div>
          <label class="field">模拟传感器故障
            <select v-model="form.stream_fault">
              <option value="none">关闭</option>
              <option value="dropout">掉线</option>
              <option value="stuck">卡死</option>
              <option value="spike">尖峰</option>
            </select>
          </label>
          <div v-if="orientationEnabled" class="pair">
            <label class="field">模拟佩戴角度（度）
              <input type="number" min="-180" max="180" step="any" v-model.number="form.orientation_degrees">
            </label>
            <label class="field">旋转类型
              <select v-model="form.orientation_axis">
                <option value="tilt">倾斜</option>
                <option value="yaw">绕重力轴旋转</option>
              </select>
            </label>
          </div>
          <div class="pair">
            <label class="field">批量大小<input type="number" min="1" max="1000" v-model.number="form.batch_size"></label>
            <label class="field">窗口顺序<select v-model="form.order"><option value="file">文件顺序</option><option value="shuffle">随机</option><option value="reverse">逆序</option></select></label>
          </div>
          <div class="preset-actions">
            <button type="button" class="quiet author-size" @click="applyPreset('author')">作者配置（{{catalog.presets.author[form.dataset].batch_size}}）</button>
            <button type="button" class="quiet author-size" @click="applyPreset('paper')">论文对照（{{catalog.presets.paper[form.dataset].batch_size}}）</button>
          </div>
          <label v-if="presetName==='paper'" class="panel-filter"><span>对照种子</span>
            <select v-model.number="form.seed">
              <option v-if="![1,2,3].includes(form.seed)" :value="form.seed">{{form.seed}}</option>
              <option v-for="seed in [1,2,3]" :key="seed" :value="seed">{{seed}}</option>
            </select>
          </label>
          <details class="advanced">
            <summary>自适应超参数</summary>
            <div class="pair">
              <label class="field">随机种子<input type="number" min="0" max="4294967295" v-model.number="form.seed"></label>
              <label class="field">每类支持上限<input type="number" min="1" max="100" v-model.number="form.support_limit"></label>
              <label class="field">OFTTA 首层先验<input type="number" min="0.001" max="1" step="any" v-model.number="form.source_prior"></label>
              <label class="field">OFTTA 顶层先验<input type="number" min="0.001" max="1" step="any" v-model.number="form.source_top_prior"></label>
              <label class="field">优化器学习率<input type="number" min="0.00000001" max="1" step="any" v-model.number="form.learning_rate"></label>
              <label class="field">TAST 系列近邻数<input type="number" min="1" max="100" v-model.number="form.tast_neighbors"></label>
            </div>
          </details>
        </fieldset>
        <div class="run-actions">
          <div class="run-buttons">
          <button type="button" class="primary" v-if="!isActive" :disabled="session.state.busy" @click="perform('play')">
            {{run?.status==='paused' && !dirty ? '继续运行' : dirty ? '运行新实验' : '开始推理'}}
          </button>
          <button type="button" class="primary" v-else :disabled="run.status==='pausing' || session.state.busy" @click="session.control('pause')">暂停</button>
          <button type="button" :disabled="isActive || session.state.busy" @click="perform('step')">单批推理</button>
          </div>
          <button type="button" class="quiet stop" v-if="controllable(run?.status)" :disabled="session.state.busy" @click="session.control('stop')">结束实验</button>
        </div>
      </section>

      <div class="live-content">
        <section class="panel trend-panel">
          <div class="panel-title">
            <div class="title-group"><h2>推理进度</h2><span v-if="run" class="context-label" :title="run.checkpoint">{{runSpec.title}} / {{run.config.target}}</span></div>
            <div class="panel-actions">
              <label class="sr-only" for="trend-metric">显示指标</label>
              <select id="trend-metric" v-model="metric"><option value="accuracy">累计准确率</option><option value="macro_f1">累计宏 F1</option><option value="batch_accuracy">单批准确率</option></select>
              <select aria-label="纵轴范围" v-model="scale"><option value="auto">自动放大</option><option value="full">0–100%</option></select>
              <span class="status" :data-status="run?.status"><i></i>{{statusText[run?.status] || '待运行'}}</span>
            </div>
          </div>
          <div class="progress-row"><progress :value="progress" max="1" aria-label="已完成窗口"></progress><span>{{run?.processed ?? 0}} / {{run?.total ?? '—'}} 窗口</span></div>
          <p v-if="run?.error" class="notice" role="alert">{{run.error}}</p>
          <trend-chart :rows="session.state.timeline" :total="run?.total" :methods="methods" :metric="metric" :scale="scale"/>
          <div class="metric-strip" role="region" aria-label="各算法当前指标" tabindex="0">
            <div v-for="name in methods" :key="name"><span :style="{color:COLORS[name]}">{{name}}</span><strong>{{percent(run?.metrics[name]?.[metric])}}</strong></div>
          </div>
        </section>

        <adaptation-panel v-if="oftta" :key="run.id" :run="run" :timeline="session.state.timeline" :spec="runSpec"/>
        <source-data-panel :dataset="form.dataset" :target="form.target" :spec="selectedSpec"/>
      </div>
    </div>
  `,
};
