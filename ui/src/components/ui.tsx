import React from 'react';

export function Card({ title, subtitle, right, children, className = '' }: {
  title?: React.ReactNode;
  subtitle?: React.ReactNode;
  right?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <section className={`rounded-2xl border border-slate-800 bg-slate-900/60 shadow-sm ${className}`}>
      {(title || right) && (
        <header className="flex items-start justify-between gap-3 border-b border-slate-800 px-5 py-3.5">
          <div>
            {title && <h3 className="text-sm font-semibold text-slate-100">{title}</h3>}
            {subtitle && <p className="mt-0.5 text-xs text-slate-400">{subtitle}</p>}
          </div>
          {right}
        </header>
      )}
      <div className="p-5">{children}</div>
    </section>
  );
}

export function Stat({ label, value, hint, tone = 'default' }: {
  label: string;
  value: React.ReactNode;
  hint?: React.ReactNode;
  tone?: 'default' | 'good' | 'bad' | 'accent';
}) {
  const color = {
    default: 'text-slate-100',
    good: 'text-emerald-400',
    bad: 'text-rose-400',
    accent: 'text-sky-400',
  }[tone];
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/60 px-4 py-3">
      <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400">{label}</div>
      <div className={`mt-1 font-mono text-2xl font-semibold tabular-nums ${color}`}>{value}</div>
      {hint && <div className="mt-0.5 text-xs text-slate-500">{hint}</div>}
    </div>
  );
}

export function Segmented<T extends string>({ options, value, onChange, disabled }: {
  options: { value: T; label: string }[];
  value: T;
  onChange: (v: T) => void;
  disabled?: boolean;
}) {
  return (
    <div className="flex flex-wrap gap-1.5">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          disabled={disabled}
          onClick={() => onChange(o.value)}
          className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition disabled:cursor-not-allowed disabled:opacity-50 ${
            o.value === value
              ? 'border-sky-500 bg-sky-500/15 text-sky-300'
              : 'border-slate-700 bg-slate-800/60 text-slate-300 hover:border-slate-500'
          }`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Pill({ children, tone = 'default' }: { children: React.ReactNode; tone?: 'default' | 'good' | 'bad' | 'warn' }) {
  const cls = {
    default: 'bg-slate-800 text-slate-300 border-slate-700',
    good: 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30',
    bad: 'bg-rose-500/10 text-rose-300 border-rose-500/30',
    warn: 'bg-amber-500/10 text-amber-300 border-amber-500/30',
  }[tone];
  return <span className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs ${cls}`}>{children}</span>;
}

export function Meter({ label, value, max, fmt, invert = false }: {
  label: string;
  value: number;
  max: number;
  fmt?: (v: number) => string;
  invert?: boolean; // invert=true: high value is bad
}) {
  const frac = Math.max(0, Math.min(1, value / max));
  const good = invert ? 1 - frac : frac;
  const color = good > 0.6 ? 'bg-emerald-500' : good > 0.3 ? 'bg-amber-500' : 'bg-rose-500';
  return (
    <div>
      <div className="flex justify-between text-xs">
        <span className="text-slate-400">{label}</span>
        <span className="font-mono text-slate-200">{fmt ? fmt(value) : value.toFixed(1)}</span>
      </div>
      <div className="mt-1 h-1.5 rounded-full bg-slate-800">
        <div className={`h-1.5 rounded-full ${color} transition-all`} style={{ width: `${frac * 100}%` }} />
      </div>
    </div>
  );
}

export function ErrorBox({ error }: { error: string }) {
  return <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">{error}</div>;
}
