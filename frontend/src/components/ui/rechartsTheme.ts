/** Shared Recharts axis, grid, and tooltip styling. Colours come from theme tokens. */
export const MX_CHART = {
  margin: { top: 8, right: 12, left: 0, bottom: 4 },
  gridStroke: 'var(--chart-grid)',
  axisStroke: 'var(--chart-axis)',
  tick: { fill: 'var(--chart-axis)', fontSize: 10, fontFamily: 'JetBrains Mono, monospace' },
  tooltip: {
    contentStyle: {
      background: 'var(--panel-strong)',
      border: '1px solid var(--border)',
      borderRadius: 8,
      fontSize: 11,
      fontFamily: 'JetBrains Mono, monospace',
      color: 'var(--text)',
    },
    labelStyle: { color: 'var(--text-3)' },
  },
  line: { stroke: 'var(--info)', strokeWidth: 2, dot: false },
} as const;
