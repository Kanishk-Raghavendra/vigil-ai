import { useEffect, useState } from 'react';
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api, pct, RealRun } from '../api';
import { Card, Pill, Segmented, Stat } from './ui';

const tooltipStyle = { background: '#0f172a', border: '1px solid #334155', fontSize: 12 };

/** Synthetic -> real transfer: the deployed gate on human-labelled real bad-weather footage. */
export function RealWeather() {
  const [runs, setRuns] = useState<RealRun[]>([]);
  const [source, setSource] = useState<string | null>(null);
  const [sel, setSel] = useState('');

  useEffect(() => {
    api.real().then((r) => {
      setRuns(r.runs);
      setSource(r.source);
      setSel((r.runs.find((x) => x.name.endsWith('_clean')) ?? r.runs[0])?.name ?? '');
    }).catch(() => undefined);
  }, []);

  if (!runs.length) {
    return (
      <Card title="Real bad-weather footage (human labels)">
        <p className="text-sm text-slate-400">
          No real-footage evaluation yet. Run <code className="text-slate-300">python -m uaev.real_eval …</code> (see the README).
        </p>
      </Card>
    );
  }
  const run = runs.find((r) => r.name === sel) ?? runs[0];
  const y = run['stock_yolo_conf_0.25'];
  const g = run.gate_deployed_threshold;
  const m = run.yolo_conf_matched_to_gate_recall;
  const seqData = run.per_sequence
    .slice()
    .sort((a, b) => a.brightness - b.brightness)
    .map((s) => ({ name: s.sequence, yolo: s.yolo_fp_per_frame, gate: s.gate_fp_per_frame, brightness: s.brightness }));
  const imp = run.implausible_classes;
  const fpChange = g.fp / Math.max(y.fp, 1) - 1;
  const recallChange = g.recall / Math.max(y.recall, 1e-9) - 1;
  const matchedChange = g.fp / Math.max(m.fp, 1) - 1;

  return (
    <Card
      title="Detail: the synthetic-trained gate on real footage, clip by clip"
      subtitle={`${run.setup.sequences.length} real CCTV clips · ${run.setup.frames.toLocaleString()} human-labelled frames · ${run.setup.gt_boxes.toLocaleString()} labelled road users. The gate is used exactly as trained on synthetic VIRAT corruptions; nothing is tuned on this data.`}
      right={runs.length > 1 ? <Segmented options={runs.map((r) => ({ value: r.name, label: r.name }))} value={run.name} onChange={setSel} /> : <Pill>{run.name}</Pill>}
    >
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="False alarms vs stock YOLO" value={`${fpChange > 0 ? '+' : ''}${(100 * fpChange).toFixed(1)}%`} tone={fpChange < 0 ? 'good' : 'bad'} hint={`${y.fp_per_frame.toFixed(2)} → ${g.fp_per_frame.toFixed(2)} per frame`} />
        <Stat label="Recall vs stock YOLO" value={`${recallChange > 0 ? '+' : ''}${(100 * recallChange).toFixed(1)}%`} tone={recallChange < -0.05 ? 'bad' : 'default'} hint={`${pct(y.recall)} → ${pct(g.recall)}`} />
        <Stat label="vs YOLO at equal recall" value={`${matchedChange > 0 ? '+' : ''}${(100 * matchedChange).toFixed(1)}%`} tone={matchedChange < 0 ? 'good' : 'bad'} hint={`false alarms; conf threshold ${m.threshold.toFixed(2)}`} />
        <Stat
          label="Separation (AUROC)"
          value={run.ranking ? run.ranking.gate_trust.auroc.toFixed(3) : '—'}
          tone="accent"
          hint={run.ranking ? `YOLO confidence: ${run.ranking.yolo_conf.auroc.toFixed(3)}` : undefined}
        />
      </div>

      <div className="mt-5 grid gap-5 lg:grid-cols-[2fr_1fr]">
        <div>
          <div className="mb-2 text-xs font-medium text-slate-400">False alarms per frame, by clip (darkest first)</div>
          <div className="h-64">
            <ResponsiveContainer>
              <BarChart data={seqData} margin={{ left: -15, right: 8, top: 4 }}>
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                <XAxis dataKey="name" stroke="#64748b" fontSize={10} interval={0} angle={-35} textAnchor="end" height={70} />
                <YAxis stroke="#64748b" fontSize={11} />
                <Tooltip contentStyle={tooltipStyle} formatter={(v: number) => v.toFixed(2)} labelFormatter={(l) => {
                  const s = seqData.find((x) => x.name === l);
                  return `${l} · brightness ${s?.brightness ?? '?'}`;
                }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="yolo" name="Stock YOLO" fill="#94a3b8" isAnimationActive={false} />
                <Bar dataKey="gate" name="Physics-constrained gate" fill="#0ea5e9" isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
        <div className="space-y-3">
          <div className="rounded-xl border border-slate-800 bg-slate-950/50 p-4">
            <div className="text-xs font-medium uppercase tracking-wider text-slate-400">Obvious hallucinations</div>
            <p className="mt-1 text-xs text-slate-500">Classes that can't be in a road scene (boat, train, airplane, animals). The dataset doesn't label them, so they're excluded above and counted here.</p>
            <div className="mt-3 flex items-end gap-4 font-mono">
              <div><div className="text-2xl text-rose-400">{imp.stock_yolo_alerts}</div><div className="text-xs text-slate-500">stock YOLO</div></div>
              <div className="pb-1 text-slate-600">→</div>
              <div><div className="text-2xl text-emerald-400">{imp.gate_kept}</div><div className="text-xs text-slate-500">gate</div></div>
            </div>
            {Object.keys(imp.by_class).length > 0 && (
              <div className="mt-2 flex flex-wrap gap-1.5">
                {Object.entries(imp.by_class).map(([k, v]) => <Pill key={k}>{k} × {v}</Pill>)}
              </div>
            )}
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-950/50 p-4 text-xs leading-relaxed text-slate-400">
            Ground truth: human instance labels of road users (car, truck, bus, person, bicycle, motorbike). Each labelled frame is scored after
            running the wrapper on the 4 preceding video frames (10 fps), so the temporal cue has real history.
            <div className="mt-2 text-slate-500">Source: {source}</div>
          </div>
        </div>
      </div>
    </Card>
  );
}
