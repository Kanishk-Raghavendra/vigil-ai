import { useEffect, useState } from 'react';
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api, Study } from '../api';
import { Card, Pill, Stat } from './ui';

const tooltipStyle = { background: '#0f172a', border: '1px solid #334155', fontSize: 12 };
const signed = (x: number) => `${x > 0 ? '+' : ''}${(100 * x).toFixed(1)}%`;

const TYPE_LABELS: Record<string, string> = {
  wrong_class: 'Wrong class on a real object',
  background: 'Box on nothing (true hallucination)',
  poor_box: 'Badly placed box on a real object',
  duplicate: 'Duplicate box',
};

/** The real-footage study: why synthetic training failed and what works instead. */
export function RealStudy() {
  const [s, setS] = useState<Study | null>(null);
  useEffect(() => {
    api.study().then(setS).catch(() => undefined);
  }, []);
  if (!s || !s.E4 || !s.E3 || !s.E1) return null;

  const e1 = s.E1;
  const removedKeys = Object.keys(Object.values(e1.by_type)[0] ?? {}).filter((k) => k.startsWith('removed_by_'));
  const synthKey = removedKeys.find((k) => k.includes('synthetic'));
  const realKey = removedKeys.find((k) => k !== synthKey);
  const typeData = Object.entries(e1.by_type)
    .filter(([, v]) => v.count >= 5)
    .sort((a, b) => b[1].count - a[1].count)
    .map(([t, v]) => ({
      name: TYPE_LABELS[t] ?? t,
      count: v.count,
      synthetic: synthKey ? 100 * v[synthKey] : 0,
      real: realKey ? 100 * v[realKey] : 0,
    }));

  const e3 = s.E3.gates;
  const e4 = s.E4.methods;
  const e6 = s.E6?.methods ?? {};
  const rows: { train: string; evidence: string; auroc: number; fp: number; recall: number; ci?: [number, number]; highlight?: boolean }[] = [];
  const add3 = (k: string, evidence: string) =>
    e3[k] && rows.push({ train: 'Synthetic VIRAT only', evidence, auroc: e3[k].auroc, fp: e3[k].fp_change_deployed, recall: e3[k].recall_change_deployed });
  const add4 = (m: Record<string, typeof e4[string]>, k: string, train: string, evidence: string, highlight = false) =>
    m[k] && rows.push({ train, evidence, auroc: m[k].auroc, fp: m[k].fp_change_vs_tuned_conf ?? 0, recall: m[k].recall_change_vs_tuned_conf ?? 0, ci: m[k].fp_change_ci95, highlight });
  add3('physics_lr:full', 'v1 cues (absolute quality + class prior)');
  add3('physics_lr:invariant', 'v2 camera-invariant cues');
  add4(e4, 'physics_lr:full', 'Real, other 6 intersections', 'v1 cues');
  add4(e4, 'physics_lr:invariant', 'Real, other 6 intersections', 'v2 camera-invariant cues', true);
  add4(e6, 'physics_lr:invariant_class', '+ 20% of the new site', 'v2 camera-invariant + class');

  const best = e4['physics_lr:invariant'];
  const conf = e4['conf'];
  const res = s.E2 ? Object.entries(s.E2) : [];

  return (
    <Card
      title="Real-footage study: what transfers, what doesn't"
      subtitle={`AAU RainSnow: 22 clips from 7 intersections in real rain and snow, ${s.E4.n_test_frames.toLocaleString()} human-labelled frames. Every gate is tested on intersections it never saw.`}
      right={<Pill tone="good">human labels</Pill>}
    >
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="False alarms, unseen sites" value={signed(best?.fp_change_vs_tuned_conf ?? 0)} tone="good" hint={best?.fp_change_ci95 ? `95% CI ${signed(best.fp_change_ci95[0])} … ${signed(best.fp_change_ci95[1])}` : ''} />
        <Stat label="Recall cost" value={signed(best?.recall_change_vs_tuned_conf ?? 0)} hint="vs tuned confidence threshold" />
        <Stat label="AUROC" value={best?.auroc.toFixed(3) ?? '—'} tone="accent" hint={`YOLO confidence: ${conf?.auroc.toFixed(3)}`} />
        <Stat label="Synthetic-only training" value={signed(e3['physics_lr:full']?.fp_change_deployed ?? 0)} tone="bad" hint="v1 gate on real footage" />
      </div>

      <div className="mt-5 overflow-x-auto">
        <table className="w-full text-left text-sm">
          <thead className="text-xs text-slate-400">
            <tr className="border-b border-slate-800">
              <th className="py-2 font-medium">Trained on</th>
              <th className="font-medium">Evidence</th>
              <th className="font-medium">AUROC</th>
              <th className="font-medium">False alarms</th>
              <th className="font-medium">Recall</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70">
            {rows.map((r, i) => (
              <tr key={i} className={r.highlight ? 'bg-sky-500/5' : ''}>
                <td className="py-2.5 text-slate-200">{r.train} {r.highlight && <Pill tone="good">real-weather gate</Pill>}</td>
                <td className="text-slate-300">{r.evidence}</td>
                <td className="font-mono text-slate-300">{r.auroc.toFixed(3)}</td>
                <td className={`font-mono ${r.fp < 0 ? 'text-emerald-400' : 'text-rose-300'}`}>
                  {signed(r.fp)} {r.ci && <span className="text-xs text-slate-500">[{signed(r.ci[0])}, {signed(r.ci[1])}]</span>}
                </td>
                <td className={`font-mono ${r.recall < -0.03 ? 'text-rose-300' : 'text-slate-300'}`}>{signed(r.recall)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="mt-2 text-xs text-slate-500">
          Changes are relative to stock YOLO (synthetic rows) or to a confidence threshold tuned on the same training data (real rows). Thresholds are always set on
          training data only. Brackets: 95% bootstrap CI over clips.
        </p>
      </div>

      <div className="mt-6 grid gap-6 lg:grid-cols-[3fr_2fr]">
        <div>
          <div className="mb-1 text-xs font-medium text-slate-400">
            What YOLO's {e1.total_yolo_false_alarms.toLocaleString()} false alarms are, and how many each gate removes
          </div>
          <div className="h-60">
            <ResponsiveContainer>
              <BarChart data={typeData} layout="vertical" margin={{ left: 10, right: 16 }}>
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" horizontal={false} />
                <XAxis type="number" stroke="#64748b" fontSize={11} unit="%" domain={[0, 100]} />
                <YAxis type="category" dataKey="name" stroke="#94a3b8" fontSize={11} width={200} interval={0} />
                <Tooltip contentStyle={tooltipStyle} formatter={(v: number) => `${v.toFixed(0)}% removed`} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="synthetic" name="Synthetic-trained gate" fill="#94a3b8" isAnimationActive={false} />
                <Bar dataKey="real" name="Real-trained gate (unseen site)" fill="#0ea5e9" isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-1 flex flex-wrap gap-2 text-xs text-slate-500">
            {typeData.map((t) => <span key={t.name}>{t.name.split(' (')[0]}: <b className="text-slate-300">{t.count}</b></span>)}
          </div>
        </div>
        <ul className="space-y-3 text-sm text-slate-300">
          <li>
            <b className="text-slate-100">Synthetic corruptions don't teach real weather.</b> Every gate trained only on synthetic VIRAT ranks real detections worse
            than YOLO's own confidence.
          </li>
          <li>
            <b className="text-slate-100">Camera-invariant evidence is what generalises.</b> Trained on real footage, the v1 cues barely help on a new
            intersection; quality measured relative to the frame and the camera, plus tracking, cuts false alarms by a quarter.
          </li>
          <li>
            <b className="text-slate-100">Most false alarms sit on real objects.</b> Wrong-class and badly placed boxes can't be fixed by an image-quality
            filter. Of true hallucinations, the real-trained gate removes most.
          </li>
          {res.length > 1 && (
            <li>
              <b className="text-slate-100">Not a resolution artefact.</b> The synthetic-trained gate scores AUROC{' '}
              {res.map(([k, v]) => `${v.auroc_gate.toFixed(3)} (${k})`).join(' vs ')}: upscaling to its training resolution doesn't help.
            </li>
          )}
        </ul>
      </div>
    </Card>
  );
}
