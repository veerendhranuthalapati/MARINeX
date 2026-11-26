/** Shared Recharts axis, grid, and tooltip styling for dark intelligence UI */
export const MX_CHART = {
  margin: { top: 8, right: 12, left: 0, bottom: 4 },
  gridStroke: 'rgba(53, 213, 245, 0.12)',
  axisStroke: 'rgba(99, 117, 141, 0.6)',
  tick: { fill: '#91A6C2', fontSize: 10, fontFamily: 'JetBrains Mono, monospace' },
  tooltip: {
    contentStyle: {
      background: '#091426',
      border: '1px solid rgba(53, 213, 245, 0.22)',
      borderRadius: 8,
      fontSize: 11,
      fontFamily: 'JetBrains Mono, monospace',
      color: '#EAF2FF',
    },
    labelStyle: { color: '#91A6C2' },
  },
  line: { stroke: '#35D5F5', strokeWidth: 2, dot: false },
} as const;
