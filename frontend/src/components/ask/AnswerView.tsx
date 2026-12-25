import { useState, type ReactNode } from 'react';
import { ChevronDown, ExternalLink, FileText, Info, Table2 } from 'lucide-react';
import { barGeometry } from '../../lib/answer';
import { numberText } from '../../lib/format';
import { cx } from '../../lib/style';
import type { AnswerItem, AnswerRow } from '../../lib/types';

const FIRST_ROWS = 10;
const FIRST_ITEMS = 24;

const upperFirst = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

function ShowAll({ total, open, onToggle }: { total: number; open: boolean; onToggle: () => void }) {
  return (
    <button onClick={onToggle} className="inline-flex items-center gap-1 text-sm text-accent hover:underline" aria-expanded={open}>
      {open ? 'Show fewer' : `Show all ${total}`}
      <ChevronDown className={cx('h-3.5 w-3.5 transition-transform duration-150', open && 'rotate-180')} />
    </button>
  );
}

/** The answer in large type, with what it is an answer to underneath. */
function Headline({ value, children }: { value: string; children?: ReactNode }) {
  return (
    <div>
      <p className={cx('break-words font-semibold tracking-tight text-ink', value.length > 40 ? 'text-xl' : 'text-[1.75rem] leading-9')}>{value}</p>
      {children && <p className="mt-1 text-base text-ink-2">{children}</p>}
    </div>
  );
}

/** One row per group, with a bar drawn from zero beside each number. */
function RowTable({ title, rows, unit }: { title?: string; rows: AnswerRow[]; unit?: string }) {
  const [open, setOpen] = useState(false);
  const numbers = rows.map((row) => row.value);
  const named = rows.some((row) => row.name);
  const bars = !named && rows.length > 1 && numbers.every((value) => typeof value === 'number') ? barGeometry(numbers as number[]) : null;
  const shown = open ? rows : rows.slice(0, FIRST_ROWS);
  return (
    <div className="space-y-2">
      {title && <p className="text-read font-medium text-ink">{title}</p>}
      <div className="overflow-hidden rounded-xl border border-line bg-surface">
        <table className="w-full text-base">
          <caption className="sr-only">{title}</caption>
          <tbody>
            {shown.map((row, index) => (
              <tr key={`${row.label}-${index}`} className="border-line transition-colors hover:bg-surface-2 [&:not(:first-child)]:border-t">
                <th scope="row" className={cx('max-w-0 truncate px-4 py-2 text-left font-normal text-ink-2', bars ? 'w-[34%]' : 'w-1/3')} title={row.label}>
                  {row.label}
                </th>
                {named && <td className="px-2 py-2 font-medium text-ink">{row.name}</td>}
                {bars && (
                  <td className="py-2" aria-hidden>
                    <div className="relative h-2.5">
                      <div
                        className={cx('absolute inset-y-0 min-w-px bg-chart', (row.value as number) < 0 ? 'rounded-l' : 'rounded-r')}
                        style={{ left: `${bars[index].left}%`, width: `${bars[index].width}%` }}
                      />
                    </div>
                  </td>
                )}
                <td className="w-px whitespace-nowrap px-4 py-2 text-right font-medium tabular-nums text-ink">
                  {numberText(row.value)}
                  {unit}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {rows.length > FIRST_ROWS && <ShowAll total={rows.length} open={open} onToggle={() => setOpen(!open)} />}
    </div>
  );
}

function ItemList({ title, items }: { title?: string; items: string[] }) {
  const [open, setOpen] = useState(false);
  const shown = open ? items : items.slice(0, FIRST_ITEMS);
  return (
    <div className="space-y-2">
      {title && <p className="text-read font-medium text-ink">{title}</p>}
      <ul className="flex flex-wrap gap-1.5">
        {shown.map((item, index) => (
          <li key={index} className="rounded-lg border border-line bg-surface px-2.5 py-1 text-base tabular-nums text-ink">{item}</li>
        ))}
      </ul>
      {items.length > FIRST_ITEMS && <ShowAll total={items.length} open={open} onToggle={() => setOpen(!open)} />}
    </div>
  );
}

function Fields({ title, fields }: { title?: string; fields: Array<{ label: string; value: unknown }> }) {
  return (
    <div className="space-y-2">
      {title && <p className="text-read font-medium text-ink">{title}</p>}
      <dl className="overflow-hidden rounded-xl border border-line bg-surface text-base">
        {fields.map((field) => (
          <div key={field.label} className="flex gap-4 border-line px-4 py-2 [&:not(:first-child)]:border-t">
            <dt className="w-1/3 shrink-0 text-ink-2">{upperFirst(field.label)}</dt>
            <dd className="min-w-0 break-words font-medium tabular-nums text-ink">{numberText(field.value)}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

/** Where an answer was found. The full passage opens in place, so it can be checked without leaving. */
function Source({ source, passage }: { source: NonNullable<AnswerItem['source']>; passage?: string }) {
  const [open, setOpen] = useState(false);
  const where = [source.document, source.section].filter(Boolean).join(' · ');
  if (source.url && /^https?:\/\//i.test(source.url)) {
    return (
      <a href={source.url} target="_blank" rel="noreferrer noopener" className="inline-flex max-w-full items-center gap-1.5 text-sm text-accent hover:underline">
        <ExternalLink className="h-3.5 w-3.5 shrink-0" />
        <span className="truncate">{where || source.url}</span>
      </a>
    );
  }
  if (!passage) {
    return (
      <p className="flex items-center gap-1.5 text-sm text-ink-3">
        <Table2 className="h-3.5 w-3.5 shrink-0" />
        <span className="truncate">From {where}</span>
      </p>
    );
  }
  return (
    <div>
      <button
        onClick={() => setOpen(!open)}
        aria-expanded={open}
        className="inline-flex max-w-full items-center gap-1.5 rounded-lg border border-line bg-surface px-2.5 py-1 text-sm text-ink-2 transition-colors hover:border-line-strong hover:text-ink"
      >
        <FileText className="h-3.5 w-3.5 shrink-0 text-ink-3" />
        <span className="truncate">{where}</span>
        <ChevronDown className={cx('h-3.5 w-3.5 shrink-0 text-ink-3 transition-transform duration-150', open && 'rotate-180')} />
      </button>
      {open && <Quote>{passage}</Quote>}
    </div>
  );
}

const Quote = ({ children }: { children: ReactNode }) => (
  <blockquote className="enter mt-2 whitespace-pre-wrap border-l-2 border-line-strong pl-3 text-base text-ink-2">{children}</blockquote>
);

/** The value itself, drawn in the way that suits its kind. */
function Value({ item }: { item: AnswerItem }) {
  switch (item.kind) {
    case 'number':
      return <Headline value={item.headline ?? item.text}>{item.title || item.reading}</Headline>;
    case 'name':
      return (
        <div>
          <Headline value={item.headline ?? item.text}>{item.detail && upperFirst(item.detail)}</Headline>
          {item.title && <p className="mt-1 text-sm text-ink-3">{item.title}</p>}
        </div>
      );
    case 'table':
      if (!item.rows?.length) break;
      return (
        <div className="space-y-3">
          {item.headline && <Headline value={item.headline}>Difference</Headline>}
          <RowTable title={item.title} rows={item.rows} unit={item.unit} />
        </div>
      );
    case 'list':
      if (!item.items?.length) break;
      return <ItemList title={item.title || item.reading} items={item.items} />;
    case 'record':
      if (!item.fields?.length) break;
      return <Fields title={item.title} fields={item.fields} />;
    default:
      break;
  }
  return <p className="whitespace-pre-wrap break-words text-read text-ink">{item.text}</p>;
}

export function AnswerItemView({ item, asked, numbered }: { item: AnswerItem; asked: string; numbered: boolean }) {
  // A follow-up is answered as a fuller question, so say which one unless the answer already does.
  const says = item.title || item.reading;
  const repeated = numbered && !!says && says.toLowerCase() === item.question?.toLowerCase(); // the heading already says it
  const understood = !numbered && !says && item.question && item.question.toLowerCase() !== asked.toLowerCase() ? item.question : null;
  return (
    <div className="space-y-2.5">
      {numbered && item.question && <h3 className="text-sm font-medium text-ink-3">{upperFirst(item.question)}</h3>}
      <Value item={repeated ? { ...item, title: undefined, reading: undefined } : item} />
      {item.source && <Source source={item.source} passage={item.passage} />}
      {item.closest && (
        <div className="space-y-2">
          <Quote>{item.closest.text}</Quote>
          <p className="flex items-center gap-1.5 text-sm text-ink-3"><FileText className="h-3.5 w-3.5" />{item.closest.document}</p>
        </div>
      )}
      {understood && item.kind !== 'failure' && <p className="text-sm text-ink-3">Understood as: {understood}</p>}
      {item.notes && item.notes.length > 0 && (
        <p className="flex items-start gap-1.5 text-sm text-ink-2">
          <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-ink-3" />
          {item.notes.join(' ')}
        </p>
      )}
    </div>
  );
}

/** Text written by a language model; its [T1] citations point at the step each claim came from. */
export function WrittenAnswer({ text }: { text: string }) {
  return (
    <p className="whitespace-pre-wrap break-words text-read text-ink">
      {text.split(/(\[T\d+\])/g).map((part, index) =>
        /^\[T\d+\]$/.test(part) ? (
          <span key={index} title={`From step ${part.slice(2, -1)}`} className="mx-0.5 rounded bg-surface-3 px-1 font-mono text-xs text-ink-2">{part.slice(2, -1)}</span>
        ) : (
          <span key={index}>{part}</span>
        ),
      )}
    </p>
  );
}
