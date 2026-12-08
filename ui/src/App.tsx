import { useEffect, useState } from 'react';
import { Activity, BarChart3, BookOpen, Eye, ShieldCheck } from 'lucide-react';
import { api } from './api';
import { LiveDemo } from './pages/LiveDemo';
import { Results } from './pages/Results';
import { Method } from './pages/Method';
import { LvlmChecker } from './pages/LvlmChecker';

type Tab = 'demo' | 'lvlm' | 'results' | 'method';

const TABS: { id: Tab; label: string; icon: typeof Activity }[] = [
  { id: 'demo', label: 'Live demo', icon: Activity },
  { id: 'lvlm', label: 'VLM checker', icon: Eye },
  { id: 'results', label: 'Results', icon: BarChart3 },
  { id: 'method', label: 'How it works', icon: BookOpen },
];

function readTab(): Tab {
  const h = window.location.hash.replace('#', '');
  return (TABS.some((t) => t.id === h) ? h : 'demo') as Tab;
}

export default function App() {
  const [tab, setTab] = useState<Tab>(readTab);
  const [health, setHealth] = useState<{ ok: boolean; text: string }>({ ok: false, text: 'connecting…' });

  useEffect(() => {
    const onHash = () => setTab(readTab());
    window.addEventListener('hashchange', onHash);
    api
      .health()
      .then((h) => setHealth({ ok: h.weights_present && h.gate_present, text: `${h.weights} · ${h.device ?? 'no device'} · ${h.gate_name ?? 'no gate'}` }))
      .catch(() => setHealth({ ok: false, text: 'backend offline' }));
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  const go = (t: Tab) => {
    window.location.hash = t;
    setTab(t);
  };

  return (
    <div className="min-h-screen bg-slate-950">
      <header className="sticky top-0 z-10 border-b border-slate-800 bg-slate-950/85 backdrop-blur">
        <div className="mx-auto flex max-w-[1500px] flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-sky-500/15 text-sky-400">
              <ShieldCheck size={20} />
            </div>
            <div>
              <h1 className="text-sm font-semibold text-slate-100">Uncertainty-Aware Edge Vision</h1>
              <p className="text-xs text-slate-400">Cutting false CCTV alerts from edge detectors under bad conditions</p>
            </div>
          </div>
          <nav className="flex gap-1 rounded-xl border border-slate-800 bg-slate-900/60 p-1">
            {TABS.map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => go(t.id)}
                className={`inline-flex items-center gap-2 rounded-lg px-3 py-1.5 text-sm transition ${
                  tab === t.id ? 'bg-slate-800 text-slate-100' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                <t.icon size={15} /> {t.label}
              </button>
            ))}
          </nav>
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <span className={`h-2 w-2 rounded-full ${health.ok ? 'bg-emerald-500' : 'bg-rose-500'}`} />
            <span className="font-mono">{health.text}</span>
          </div>
        </div>
      </header>
      <main className="mx-auto max-w-[1500px] px-4 py-6 sm:px-6">
        {tab === 'demo' && <LiveDemo />}
        {tab === 'lvlm' && <LvlmChecker />}
        {tab === 'results' && <Results />}
        {tab === 'method' && <Method />}
      </main>
    </div>
  );
}
