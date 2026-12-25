import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { ArrowUp, Paperclip, SlidersHorizontal, Square } from 'lucide-react';
import { FILE_TYPES } from '../../lib/files';
import { cx } from '../../lib/style';
import { IconButton, Toggle } from '../ui';

/** Extra options that most questions never need, kept out of the way. */
function OptionsMenu({ failureInjection, onFailureInjection }: { failureInjection: boolean; onFailureInjection: (value: boolean) => void }) {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return undefined;
    const outside = (event: PointerEvent) => !box.current?.contains(event.target as Node) && setOpen(false);
    const escape = (event: KeyboardEvent) => event.key === 'Escape' && setOpen(false);
    window.addEventListener('pointerdown', outside);
    window.addEventListener('keydown', escape);
    return () => {
      window.removeEventListener('pointerdown', outside);
      window.removeEventListener('keydown', escape);
    };
  }, [open]);

  return (
    <div className="relative" ref={box}>
      <IconButton icon={SlidersHorizontal} label="Options" active={open || failureInjection} aria-expanded={open} onClick={() => setOpen(!open)} />
      {open && (
        <div className="enter absolute bottom-10 left-0 z-20 w-72 rounded-xl border border-line-strong bg-surface p-3 shadow-lg">
          <Toggle checked={failureInjection} onChange={onFailureInjection} label="Show how it recovers from errors" />
          <p className="mt-1.5 text-xs text-ink-3">
            Makes the first attempt at every step fail on purpose, so you can watch the agent find another way. These failures are never learned from.
          </p>
        </div>
      )}
    </div>
  );
}

export function Composer({
  value,
  onChange,
  onSend,
  onStop,
  onFiles,
  busy,
  uploading,
  placeholder,
  failureInjection,
  onFailureInjection,
}: {
  value: string;
  onChange: (value: string) => void;
  onSend: () => void;
  onStop: () => void;
  onFiles: (files: FileList | null) => void;
  /** A question is being worked on, so the send button becomes a stop button. */
  busy: boolean;
  uploading: boolean;
  placeholder: string;
  failureInjection: boolean;
  onFailureInjection: (value: boolean) => void;
}) {
  const field = useRef<HTMLTextAreaElement>(null);
  const picker = useRef<HTMLInputElement>(null);

  // The field grows with the question, up to about eight lines.
  useLayoutEffect(() => {
    const element = field.current;
    if (!element) return;
    element.style.height = 'auto';
    element.style.height = `${Math.min(element.scrollHeight, 208)}px`;
  }, [value]);

  // Typing can start right away; on a phone this would throw the keyboard up, so only with a mouse.
  useEffect(() => {
    if (window.matchMedia('(pointer: fine)').matches) field.current?.focus({ preventScroll: true });
  }, []);

  return (
    <form
      onSubmit={(event) => {
        event.preventDefault();
        onSend();
      }}
      className="rounded-2xl border border-line-strong bg-surface shadow-[0_1px_2px_rgb(0_0_0/0.04),0_8px_24px_-12px_rgb(0_0_0/0.16)] transition-[border-color,box-shadow] focus-within:border-accent focus-within:ring-2 focus-within:ring-accent/20"
    >
      <label htmlFor="question" className="sr-only">Your question</label>
      <textarea
        id="question"
        ref={field}
        value={value}
        rows={1}
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={(event) => {
          if (event.key !== 'Enter' || event.shiftKey || event.nativeEvent.isComposing) return;
          event.preventDefault();
          onSend();
        }}
        placeholder={placeholder}
        className="block w-full resize-none bg-transparent px-4 pb-1 pt-3.5 text-read text-ink placeholder:text-ink-3 focus:outline-none"
      />
      <div className="flex items-center gap-1 px-2 pb-2">
        <input
          ref={picker}
          type="file"
          accept={FILE_TYPES}
          multiple
          className="hidden"
          aria-label="Choose files"
          onChange={(event) => {
            onFiles(event.target.files);
            event.target.value = ''; // so the same file can be picked again
          }}
        />
        <button
          type="button"
          onClick={() => picker.current?.click()}
          aria-busy={uploading || undefined}
          disabled={uploading}
          className="inline-flex h-8 items-center gap-1.5 rounded-lg px-2 text-sm text-ink-2 transition-[background-color,transform] duration-150 hover:bg-surface-2 hover:text-ink active:scale-[0.97]"
        >
          <Paperclip className={cx('h-4 w-4', uploading && 'thinking')} />
          {uploading ? 'Adding…' : 'Add a file'}
        </button>
        <OptionsMenu failureInjection={failureInjection} onFailureInjection={onFailureInjection} />
        <span className="ml-auto mr-1 hidden text-xs text-ink-3 sm:inline">{failureInjection ? 'Error recovery demo is on' : value ? 'Enter to send' : ''}</span>
        {busy ? (
          <button
            type="button"
            onClick={onStop}
            aria-label="Stop"
            title="Stop"
            className="ml-auto grid h-9 w-9 place-items-center rounded-xl bg-surface-3 text-ink transition-transform duration-150 hover:bg-line-strong active:scale-[0.94] sm:ml-0"
          >
            <Square className="h-3.5 w-3.5 fill-current" />
          </button>
        ) : (
          <button
            type="submit"
            disabled={!value.trim()}
            aria-label="Send"
            title="Send"
            className="ml-auto grid h-9 w-9 place-items-center rounded-xl bg-accent-strong text-white transition-[background-color,opacity,transform] duration-150 active:scale-[0.94] disabled:bg-surface-3 disabled:text-ink-3 disabled:active:scale-100 sm:ml-0"
          >
            <ArrowUp className="h-[18px] w-[18px]" />
          </button>
        )}
      </div>
    </form>
  );
}
