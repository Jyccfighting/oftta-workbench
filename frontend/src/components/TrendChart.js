import { COLORS } from './format.js';
import { useChartSize } from './chartSize.js';
import { FULL_RANGE, trendRange } from './trendScale.js';

const { computed, shallowRef, useId, watch } = Vue;

export const TrendChart = {
  props: ['rows', 'total', 'methods', 'metric', 'scale'],
  setup(props) {
    const zoom = shallowRef(null);
    const formatTick = value => Number(value.toFixed(2)) + '%';
    watch([() => props.rows, () => props.rows.length, () => props.metric],
      ([rows, , metric], [oldRows, , oldMetric] = []) => {
        zoom.value = rows.length ? trendRange(rows, props.methods, metric,
          oldRows === rows && oldMetric === metric ? zoom.value : null) : null;
      }, { immediate: true });
    const range = computed(() => props.scale === 'auto' && zoom.value ? zoom.value : FULL_RANGE);
    const ticks = computed(() => {
      const { start, end, step } = range.value;
      return Array.from({ length: Math.round((end - start) / step) + 1 }, (_, i) => start + i * step);
    });
    return { ...useChartSize(604, 210), range, ticks, formatTick, clipId: useId() };
  },
  methods: {
    color(name) { return COLORS[name]; },
    x(value) { return 56 + (value / (this.total || 1)) * (this.width - 68); },
    y(value) {
      const { start, end } = this.range;
      return this.height - 24 - (value - start) / (end - start) * (this.height - 38);
    },
    points(name) {
      const stride = Math.max(1, Math.ceil(this.rows.length / 350));
      return this.rows.flatMap((row, i) => {
        const value = row.methods[name]?.[this.metric];
        return value == null || (i % stride && i !== this.rows.length - 1)
          ? [] : [this.x(row.end).toFixed(2) + ',' + this.y(value * 100).toFixed(2)];
      }).join(' ');
    },
  },
  template: `
    <div class="trend">
      <svg ref="plot" :viewBox="'0 0 '+width+' '+height" role="img" aria-label="各算法随已处理窗口变化的指标">
        <defs><clipPath :id="clipId">
          <rect class="trend-reveal" x="0" y="0" :height="height"
            :style="{width: x(rows.at(-1)?.end || 0)+4+'px'}"/>
        </clipPath></defs>
        <line v-for="n in 9" :key="n" :x1="x((total || 1)*(n-1)/8)" :x2="x((total || 1)*(n-1)/8)"
          :y1="y(range.end)" :y2="y(range.start)" class="gridline"/>
        <g v-for="level in ticks" :key="level">
          <line x1="56" :x2="width-12" :y1="y(level)" :y2="y(level)" class="gridline"/>
          <text x="49" :y="y(level)+4" text-anchor="end">{{formatTick(level)}}</text>
        </g>
        <path :d="'M56 '+y(range.end)+'V'+y(range.start)+'H'+(width-12)" class="axis"/>
        <text x="56" :y="height-7">0</text>
        <text :x="width-12" :y="height-7" text-anchor="end">{{total || '—'}} 窗口</text>
        <g v-for="name in methods" :key="name">
          <polyline :clip-path="'url(#'+clipId+')'" :points="points(name)" :stroke="color(name)" class="trace"/>
          <circle v-if="rows.at(-1)?.methods[name]" class="trend-marker"
            :style="{transform:'translate('+x(rows.at(-1).end)+'px,'+y(100*rows.at(-1).methods[name][metric])+'px)'}"
            r="3" :fill="color(name)"/>
        </g>
        <text v-if="!rows.length" :x="width/2+16" :y="height/2" text-anchor="middle" class="chart-placeholder">暂无推理数据</text>
      </svg>
    </div>
  `,
};
