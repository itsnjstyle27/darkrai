// Recharts renders colors as SVG attributes, which cannot read CSS variables,
// so chart colors are resolved per theme in JS.

export const isDark = () => document.documentElement.classList.contains('dark');

export function chartTheme() {
  const dark = isDark();
  return {
    grid: dark ? '#222737' : '#e2e6ef',
    axis: dark ? '#69728a' : '#8a94a8',
    tooltipBg: dark ? '#171b27' : '#ffffff',
    tooltipBorder: dark ? '#2f3549' : '#cfd5e2',
    text: dark ? '#e7eaf3' : '#0e1424',
  };
}

export const POLICY_COLORS: Record<string, string> = {
  Random: '#94a3b8',
  'Semantic zero-shot': '#a78bfa',
  'Legacy heuristic + memory': '#f59e0b',
  'Bandit prior only': '#64748b',
  'Bandit w/o affordance': '#22d3ee',
  'Contextual bandit': '#10b981',
};

export const SERIES = ['#6d5efc', '#10b981', '#f59e0b', '#22d3ee', '#f43f5e', '#a78bfa'];

export const tooltipStyle = () => {
  const theme = chartTheme();
  return {
    contentStyle: {
      background: theme.tooltipBg,
      border: `1px solid ${theme.tooltipBorder}`,
      borderRadius: 8,
      fontSize: 12,
      color: theme.text,
    },
    labelStyle: { color: theme.text, fontWeight: 600 },
    itemStyle: { color: theme.text },
  };
};
