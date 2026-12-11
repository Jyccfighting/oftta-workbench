import { api } from '../api/client.js';

const { computed, ref, shallowReactive, watch } = Vue;

export const AdaptationPanel = {
  props: ['run', 'timeline', 'spec'],
  setup(props) {
    const selected = ref(null);
    const cached = shallowReactive(new Map());
    const error = ref('');
    const batch = computed(() => selected.value ?? props.run.batches);
    const latest = computed(() => props.run.metrics.OFTTA);
    const snapshot = computed(() => {
      if (batch.value === props.run.batches) return latest.value;
      return props.timeline[batch.value - 1]?.oftta ?? cached.get(batch.value);
    });
    const legacyBatch = computed(() => snapshot.value ? null : batch.value);
    const display = computed(() => snapshot.value ?? latest.value);

    watch(legacyBatch, (number, _, onCleanup) => {
      error.value = '';
      if (number === null) return;
      const controller = new AbortController();
      const timer = setTimeout(async () => {
        try {
          const result = await api.adaptation(props.run.id, number, controller.signal);
          if (!controller.signal.aborted) cached.set(number, result);
        } catch (err) {
          if (!controller.signal.aborted) error.value = err.message;
        }
      }, 100);
      onCleanup(() => {
        clearTimeout(timer);
        controller.abort();
      });
    });

    return { selected, batch, snapshot, display, error };
  },
  template: `
    <section class="panel adaptation-panel">
      <div class="panel-title">
        <h2>OFTTA 适应状态</h2>
        <button type="button" class="quiet" :aria-pressed="selected===null" @click="selected=null">跟随最新</button>
      </div>
      <label class="adaptation-scrubber">
        <span>第 {{batch}} / {{run.batches}} 批</span>
        <input type="range" min="1" :max="run.batches" step="1" :value="batch" :disabled="run.batches<2"
          :aria-valuetext="'第 '+batch+' 批，共 '+run.batches+' 批'" @input="selected=Number($event.target.value)">
      </label>
      <div class="adaptation-body" :aria-busy="!snapshot && !error">
        <div class="adaptation" :class="{ 'adaptation-pending': !snapshot }">
          <div><h3>逐层源统计权重（固定）</h3>
            <div class="prior-meter" v-for="(value,i) in display.priors" :key="i"><span>BN {{i+1}}</span><meter :value="value" min="0" max="1"></meter><strong>{{value.toFixed(2)}}</strong></div>
          </div>
          <div>
            <div class="support-heading">
              <h3>按伪标签保留的支持项</h3>
              <span class="support-changes" v-if="display.support_changes">
                本批纳入 <b>{{display.support_changes.added}}</b> · 淘汰 <b>{{display.support_changes.removed}}</b>
              </span>
            </div>
            <div class="support-list"><span v-for="(count,i) in display.supports" :key="i"><b>{{count}}</b>{{spec.activities[i]}}</span></div>
          </div>
        </div>
        <p v-if="!snapshot" class="adaptation-status" role="status">{{error || '正在读取该批状态…'}}</p>
      </div>
    </section>
  `,
};
