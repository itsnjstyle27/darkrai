import type { ButtonHTMLAttributes, ComponentType, ReactNode } from 'react';
import { AlertTriangle, Loader2 } from 'lucide-react';
import { cx, type Tone } from '../lib/style';


export function Card({ children, className = '', padded = true }: { children: ReactNode; className?: string; padded?: boolean }) {
  return (
    <section className={cx('rounded-lg border border-line bg-surface', padded && 'p-4', className)}>
      {children}
    </section>
  );
}

/** A panel's header bar. Use `flush` inside an unpadded card; otherwise it cancels the card's padding. */
export function CardHeader({
  title,
  subtitle,
  action,
  flush = false,
}: {
  title: ReactNode;
  subtitle?: ReactNode;
  action?: ReactNode;
  flush?: boolean;
}) {
  return (
    <div className={cx('flex items-start justify-between gap-3 border-b border-line px-4 py-2.5', !flush && '-mx-4 -mt-4 mb-4')}>
      <div className="min-w-0">
        <h2 className="text-sm font-semibold text-ink">{title}</h2>
        {subtitle && <p className="text-xs text-ink-3">{subtitle}</p>}
      </div>
      {action && <div className="flex shrink-0 items-center gap-2">{action}</div>}
    </div>
  );
}

export function PageHeader({ title, description, actions }: { title: ReactNode; description?: ReactNode; actions?: ReactNode }) {
  return (
    <header className="mb-6 flex flex-col gap-3 border-b border-line pb-4 sm:flex-row sm:items-start sm:justify-between">
      <div className="min-w-0">
        <h1 className="text-xl font-semibold tracking-tight text-ink">{title}</h1>
        {description && <div className="mt-1 max-w-3xl text-sm text-ink-2">{description}</div>}
      </div>
      {actions && <div className="flex shrink-0 flex-wrap items-center gap-2">{actions}</div>}
    </header>
  );
}

/** A heading that opens a group of panels. */
export function SectionLabel({ children, action }: { children: ReactNode; action?: ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-3 pt-2">
      <h2 className="text-base font-semibold tracking-tight text-ink">{children}</h2>
      {action}
    </div>
  );
}

const tones: Record<Tone, string> = {
  neutral: 'bg-surface-2 text-ink-2',
  accent: 'bg-accent-soft text-accent',
  success: 'bg-ok-soft text-ok',
  warning: 'bg-warn-soft text-warn',
  danger: 'bg-bad-soft text-bad',
  info: 'bg-accent-soft text-accent',
};

const toneDot: Record<Tone, string> = {
  neutral: 'bg-ink-3',
  accent: 'bg-accent',
  success: 'bg-ok',
  warning: 'bg-warn',
  danger: 'bg-bad',
  info: 'bg-accent',
};

export function StatusDot({ tone = 'neutral', className = '' }: { tone?: Tone; className?: string }) {
  return <span className={cx('inline-block h-1.5 w-1.5 shrink-0 rounded-full', toneDot[tone], className)} aria-hidden />;
}

export function Badge({
  children,
  tone = 'neutral',
  className = '',
  title,
  dot = false,
}: {
  children: ReactNode;
  tone?: Tone;
  className?: string;
  title?: string;
  dot?: boolean;
}) {
  return (
    <span title={title} className={cx('inline-flex items-center gap-1.5 whitespace-nowrap rounded px-1.5 py-px text-xs font-medium', tones[tone], className)}>
      {dot && <StatusDot tone={tone} />}
      {children}
    </span>
  );
}


type ButtonVariant = 'primary' | 'secondary' | 'ghost' | 'danger';
const variants: Record<ButtonVariant, string> = {
  primary: 'bg-primary text-primary-ink hover:opacity-85',
  secondary: 'border border-line-strong bg-surface text-ink hover:bg-surface-2',
  ghost: 'text-ink-2 hover:bg-surface-2 hover:text-ink',
  danger: 'border border-line-strong bg-surface text-bad hover:bg-bad-soft',
};

export function Button({
  variant = 'secondary',
  size = 'md',
  icon: Icon,
  loading,
  className = '',
  children,
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: ButtonVariant;
  size?: 'sm' | 'md';
  icon?: ComponentType<{ className?: string }>;
  loading?: boolean;
}) {
  return (
    <button
      {...props}
      disabled={props.disabled || loading}
      aria-busy={loading || undefined}
      className={cx(
        'inline-flex items-center justify-center gap-1.5 whitespace-nowrap rounded-md font-medium transition-[background-color,opacity,transform] duration-150 active:scale-[0.97]',
        !loading && 'disabled:opacity-50 disabled:active:scale-100',
        size === 'sm' ? 'h-7 px-2.5 text-xs' : 'h-8 px-3 text-sm',
        variants[variant],
        className,
      )}
    >
      {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : Icon && <Icon className="h-3.5 w-3.5" />}
      {children}
    </button>
  );
}

const statGridColumns = {
  3: 'sm:grid-cols-3',
  4: 'sm:grid-cols-2 xl:grid-cols-4',
  5: 'sm:grid-cols-2 sm:[&>:last-child]:col-span-2 xl:grid-cols-5 xl:[&>:last-child]:col-auto',
};

/** One strip of figures, divided by hairlines. */
export function StatGrid({ children, columns = 4 }: { children: ReactNode; columns?: keyof typeof statGridColumns }) {
  return <div className={cx('grid grid-cols-1 gap-px overflow-hidden rounded-lg border border-line bg-line', statGridColumns[columns])}>{children}</div>;
}

export function Stat({ label, value, hint, tone }: { label: string; value: ReactNode; hint?: ReactNode; tone?: 'danger' }) {
  return (
    <div className="bg-surface px-4 py-3">
      <div className="text-xs text-ink-2">{label}</div>
      <div className={cx('mt-1 text-2xl font-semibold tracking-tight', tone === 'danger' ? 'text-bad' : 'text-ink')}>{value}</div>
      {hint && <div className="mt-0.5 text-xs text-ink-3">{hint}</div>}
    </div>
  );
}

export function EmptyState({
  icon: Icon,
  title,
  children,
}: {
  icon?: ComponentType<{ className?: string }>;
  title: string;
  children?: ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center px-6 py-10 text-center">
      {Icon && <Icon className="mb-3 h-5 w-5 text-ink-3" />}
      <p className="text-sm font-medium text-ink">{title}</p>
      {children && <div className="mt-1 max-w-md text-xs text-ink-2">{children}</div>}
    </div>
  );
}

export function Spinner({ label }: { label?: string }) {
  return (
    <span className="inline-flex items-center gap-2 text-xs text-ink-2">
      <Loader2 className="h-3.5 w-3.5 animate-spin" />
      {label}
    </span>
  );
}

/** Placeholder blocks shown while data loads, so an empty result is never implied. */
export function Skeleton({ className = '' }: { className?: string }) {
  return <div className={cx('skeleton', className)} aria-hidden />;
}

export function LoadingCard({ label, lines = 3 }: { label: string; lines?: number }) {
  return (
    <Card>
      <div role="status" aria-label={label} className="space-y-3">
        <Skeleton className="h-4 w-40" />
        {Array.from({ length: lines }, (_, index) => (
          <Skeleton key={index} className={cx('h-3', index === lines - 1 ? 'w-2/3' : 'w-full')} />
        ))}
      </div>
    </Card>
  );
}

export function ErrorNote({ message }: { message: string | null | undefined }) {
  if (!message) return null;
  return (
    <div role="alert" className="flex items-start gap-2 rounded-md border border-bad/30 bg-bad-soft px-3 py-2 text-sm text-bad">
      <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
      <span>{message}</span>
    </div>
  );
}

export function CodeBlock({ children, className = '', maxHeight = 'max-h-72' }: { children: ReactNode; className?: string; maxHeight?: string }) {
  return (
    <pre className={cx('overflow-auto whitespace-pre-wrap break-words rounded-md border border-line bg-surface-2 px-3 py-2.5 font-mono text-xs leading-relaxed text-ink', maxHeight, className)}>
      {children}
    </pre>
  );
}

export function Meter({ value, tone = 'neutral', label }: { value: number; tone?: 'accent' | 'neutral'; label?: string }) {
  const clamped = Math.max(0, Math.min(1, value));
  return (
    <div className="h-1 w-full overflow-hidden rounded-full bg-surface-3" role="meter" aria-valuenow={clamped} aria-valuemin={0} aria-valuemax={1} aria-label={label}>
      <div className={cx('h-full rounded-full transition-[width] duration-300', tone === 'accent' ? 'bg-accent' : 'bg-ink-3')} style={{ width: `${clamped * 100}%` }} />
    </div>
  );
}

/** A square button that shows only an icon; the label is its tooltip and its accessible name. */
export function IconButton({
  icon: Icon,
  label,
  active = false,
  className = '',
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & { icon: ComponentType<{ className?: string }>; label: string; active?: boolean }) {
  return (
    <button
      type="button"
      {...props}
      aria-label={label}
      title={label}
      className={cx(
        'grid h-8 w-8 shrink-0 place-items-center rounded-lg transition-[background-color,color,transform] duration-150 active:scale-[0.94] disabled:opacity-50',
        active ? 'bg-surface-3 text-ink' : 'text-ink-3 hover:bg-surface-2 hover:text-ink',
        className,
      )}
    >
      <Icon className="h-4 w-4" />
    </button>
  );
}

export function Tabs<T extends string>({
  tabs,
  active,
  onChange,
  label,
}: {
  tabs: Array<{ id: T; label: string; count?: number }>;
  active: T;
  onChange: (id: T) => void;
  label?: string;
}) {
  return (
    <div className="flex gap-4 overflow-x-auto [scrollbar-width:none] [&::-webkit-scrollbar]:hidden" role="tablist" aria-label={label}>
      {tabs.map((tab) => (
        <button
          key={tab.id}
          role="tab"
          aria-selected={active === tab.id}
          onClick={() => onChange(tab.id)}
          className={cx(
            'inline-flex items-center gap-1.5 whitespace-nowrap border-b-2 py-2 text-sm transition-colors',
            active === tab.id ? 'border-ink font-medium text-ink' : 'border-transparent text-ink-3 hover:text-ink',
          )}
        >
          {tab.label}
          {tab.count != null && <span className="text-xs tabular-nums text-ink-3">{tab.count}</span>}
        </button>
      ))}
    </div>
  );
}

export function Toggle({ checked, onChange, label, hint }: { checked: boolean; onChange: (value: boolean) => void; label: string; hint?: string }) {
  return (
    <label className="flex cursor-pointer select-none items-center gap-2" title={hint}>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        onClick={() => onChange(!checked)}
        className={cx('relative h-4 w-7 shrink-0 rounded-full transition-colors', checked ? 'bg-accent' : 'bg-line-strong')}
      >
        {/* left-0 anchors the knob; without it the button's centred content put it on the right while off. */}
        <span className={cx('absolute left-0 top-0.5 h-3 w-3 rounded-full bg-white transition-transform', checked ? 'translate-x-3.5' : 'translate-x-0.5')} />
      </button>
      <span className="text-sm text-ink-2">{label}</span>
    </label>
  );
}

export function KeyValue({ items }: { items: Record<string, ReactNode> }) {
  return (
    <dl className="grid grid-cols-[minmax(110px,auto)_1fr] text-sm">
      {Object.entries(items).map(([key, value]) => (
        <div key={key} className="contents [&:first-child>*]:pt-0 [&:last-child>*]:pb-0 [&:not(:first-child)>*]:border-t [&>*]:border-line [&>*]:py-2">
          <dt className="pr-4 text-ink-3">{key}</dt>
          <dd className="min-w-0 break-words text-ink">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

/** Identity for a chart's series. Text stays in ink; the coloured mark carries the identity. */
export function ChartLegend({ items }: { items: Array<{ label: string; color: string }> }) {
  return (
    <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-ink-2">
      {items.map((item) => (
        <span key={item.label} className="inline-flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-full" style={{ background: item.color }} />
          {item.label}
        </span>
      ))}
    </div>
  );
}
