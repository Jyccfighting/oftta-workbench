import { api } from './api/client.js';
import { createSession, active } from './state/session.js';
import { LivePage } from './views/LivePage.js';
import { ComparePage } from './views/ComparePage.js';
import { HistoryPage } from './views/HistoryPage.js';

const { createApp, ref, onMounted, onUnmounted } = Vue;
const pages = { live: '实时推理', compare: '算法对照', history: '实验记录' };
const views = { live: LivePage, compare: ComparePage, history: HistoryPage };
const icons = {
  live: 'M3 12h4l3-7 4 14 3-7h4',
  compare: 'M4 20h16M7 16V9m5 7V4m5 12v-5',
  history: 'M7 4h10l3 3v13H4V4h3m1 7h8m-8 4h8',
};

createApp({
  setup() {
    const catalog = ref(null);
    const page = ref('live');
    const error = ref('');
    const session = createSession();
    const navigate = () => {
      const key = location.hash.slice(1);
      page.value = Object.hasOwn(pages, key) ? key : 'live';
    };
    async function openRun(id) {
      await session.open(id);
      location.hash = 'live';
    }
    const timer = setInterval(() => {
      const run = session.state.run;
      if (!session.state.busy && session.state.id && (!run || active(run.status))) session.refresh();
    }, 450);
    onMounted(async () => {
      navigate();
      window.addEventListener('hashchange', navigate);
      try { catalog.value = await api.catalog(); } catch (e) { error.value = e.message; }
    });
    onUnmounted(() => { clearInterval(timer); window.removeEventListener('hashchange', navigate); });
    return { pages, views, icons, page, catalog, error, session, openRun };
  },
  template: `
    <div class="app-shell">
      <header class="masthead">
        <a href="#live" class="brand">
          <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="icons.live"/></svg>
          <span>OFTTA</span>
        </a>
      </header>
      <nav class="nav-rail" aria-label="工作台导航">
        <a v-for="(title,key) in pages" :key="key" :href="'#'+key" :aria-current="page===key?'page':null">
          <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="icons[key]"/></svg>
          <span>{{title}}</span>
        </a>
      </nav>
      <main class="workspace">
        <p v-if="error || session.state.error" class="notice" role="alert">{{error || session.state.error}}</p>
        <component v-if="catalog" :is="views[page]" :catalog="catalog" :session="session" @open-run="openRun"/>
        <p v-else-if="!error" class="placeholder">正在加载…</p>
      </main>
    </div>
  `,
}).mount('#app');
