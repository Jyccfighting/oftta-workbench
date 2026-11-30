import { api } from '../api/client.js';

const { computed, ref, watch } = Vue;

export const SourceDataPanel = {
  props: ['dataset', 'target', 'spec'],
  setup(props) {
    const dist = ref(null);
    const distributionError = ref('');

    watch([() => props.dataset, () => props.target], async ([dataset, target], _, onCleanup) => {
      let current = true;
      onCleanup(() => { current = false; });
      dist.value = null;
      distributionError.value = '';
      try {
        const result = await api.distribution(dataset, target);
        if (current) dist.value = result;
      } catch (e) {
        if (current) distributionError.value = e.message;
      }
    }, { immediate: true });

    const sourceCount = computed(() => dist.value?.domains.filter(row => row.role === 'source')
      .reduce((n, row) => n + row.windows, 0));
    return { dist, sourceCount, distributionError };
  },
  template: `
    <section class="panel">
      <div class="panel-title title-group"><h2>源域数据</h2>
        <span v-if="dist" class="context-label" :title="dist.checkpoint">{{spec.title}} · {{sourceCount.toLocaleString()}} 个源域窗口</span>
      </div>
      <p v-if="distributionError" class="notice" role="alert">{{distributionError}}</p>
      <div v-else-if="dist" class="scroll">
        <table class="matrix distribution">
          <thead><tr><th>受试者</th><th>角色</th><th v-for="name in spec.activities" :key="name">{{name}}</th><th>总计</th></tr></thead>
          <tbody><tr v-for="row in dist.domains" :key="row.domain"><th>{{row.domain}}</th><td><span class="role-tag" :class="row.role">{{row.role==='source'?'源域':'目标域'}}</span></td>
            <td v-for="(count,i) in row.counts" :key="i">
              <span class="heat-cell" :style="{'--fill':.06+.36*count/Math.max(1,...row.counts)}">{{count}}</span>
            </td>
            <td>{{row.windows}}</td>
          </tr></tbody>
        </table>
      </div>
      <p v-else class="placeholder">正在统计窗口…</p>
    </section>
  `,
};
