export const ConfusionTable = {
  props: ['matrix', 'labels'],
  methods: {
    tint(row, column, value) {
      const intensity = value / Math.max(1, ...this.matrix[row]);
      const rgb = row === column ? '37, 73, 236' : '205, 92, 25';
      return 'rgba(' + rgb + ',' + (.04 + intensity * .38) + ')';
    },
  },
  template: `
    <div class="scroll">
      <table class="matrix">
        <thead><tr><th>真实 ↓ / 预测 →</th><th v-for="name in labels" :key="name" :title="name">{{name}}</th></tr></thead>
        <tbody><tr v-for="(row, i) in matrix" :key="i">
          <th>{{labels[i]}}</th>
          <td v-for="(value,j) in row" :key="j" :style="{background:tint(i,j,value)}">{{value}}</td>
        </tr></tbody>
      </table>
    </div>
  `,
};
