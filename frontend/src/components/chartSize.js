const { ref, watch } = Vue;

export function useChartSize(defaultWidth, defaultHeight) {
  const plot = ref(null);
  const width = ref(defaultWidth);
  const height = ref(defaultHeight);
  watch(plot, (element, _, onCleanup) => {
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => {
      width.value = Math.max(1, Math.round(entry.contentRect.width));
      height.value = Math.max(1, Math.round(entry.contentRect.height));
    });
    observer.observe(element);
    onCleanup(() => observer.disconnect());
  }, { flush: 'post' });
  return { plot, width, height };
}
