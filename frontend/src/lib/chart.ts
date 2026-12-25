// Recharts renders colors as SVG attributes, which cannot read CSS variables,
// so chart colors are resolved per theme in JS.

export const isDark = () => document.documentElement.classList.contains('dark');

export function chartTheme() {
  const dark = isDark();
  return {
    grid: dark ? '#25272c' : '#e4e6ea',
    baseline: dark ? '#383b42' : '#cfd3d9',
    axis: dark ? '#8a9099' : '#667080',
    surface: dark ? '#131417' : '#ffffff',
    cursor: dark ? '#1a1c20' : '#f3f4f6',
    tooltipBorder: dark ? '#383b42' : '#cfd3d9',
    text: dark ? '#eceef1' : '#111418',
  };
}

// Fixed categorical order, validated for colour-blind separation on both surfaces
// (worst adjacent CVD delta E 9.1 light, 8.4 dark). Three light
// slots sit under 3:1 on white, so every chart using them has a legend and a table.
const CATEGORICAL = {
  light: ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300'],
  dark: ['#3987e5', '#d95926', '#199e70', '#c98500', '#d55181', '#008300'],
};

export const seriesColor = (slot: number) => (isDark() ? CATEGORICAL.dark : CATEGORICAL.light)[slot];

// Colour follows the policy, never its rank, so hiding a line does not repaint the others.
export const POLICY_ORDER = ['Contextual bandit', 'Bandit w/o affordance', 'Legacy heuristic + memory', 'Semantic zero-shot', 'Random', 'Bandit prior only'];

export const policyColor = (name: string) => seriesColor(Math.max(0, POLICY_ORDER.indexOf(name)));

/** Recessive axes: no tick marks, muted labels, a hairline baseline. */
export const axisStyle = () => {
  const theme = chartTheme();
  return {
    tick: { fill: theme.axis, fontSize: 12 },
    tickLine: false,
    axisLine: { stroke: theme.baseline },
  };
};

export const tooltipStyle = () => {
  const theme = chartTheme();
  return {
    contentStyle: {
      background: theme.surface,
      border: `1px solid ${theme.tooltipBorder}`,
      borderRadius: 6,
      boxShadow: '0 4px 12px rgb(0 0 0 / 0.12)',
      fontSize: 12,
      color: theme.text,
      padding: '8px 10px',
    },
    labelStyle: { color: theme.text, fontWeight: 600, marginBottom: 2 },
    itemStyle: { color: theme.text, padding: '1px 0' },
  };
};
