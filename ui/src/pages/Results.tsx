import { useEffect, useMemo, useState } from 'react';
import {
  Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts';
import { api, CORRUPTION_LABELS, GateInfo, METHOD_LABELS, pct, Results as R } from '../api';
import { Card, ErrorBox, Pill, Segmented, Stat } from '../components/ui';
import { RealWeather } from '../components/RealWeather';
import { RealStudy } from '../components/RealStudy';
import { PaperStudy } from '../components/PaperStudy';

const SERIES = [
  { key: 'yolo_conf', label: 'Stock YOLO', color: '#94a3b8' },
  { key: 'rule_quality', label: 'Quality rule', color: '#f59e0b', dash: '6 4' },
  { key: 'learned_full', label: 'Learned (unconstrained)', color: '#93c5fd' },
  { key: 'physics_full', label: 'Physics-constrained', color: '#0ea5e9' },
];

const tooltipStyle = { background: '#0f172a', border: '1px solid #334155', fontSize: 12 };

// Neutral names for gate features (the backend labels describe the "lowers trust" direction).
const FEATURE_NAMES: Record<string, string> = {
  conf: 'YOLO confidence', log_area: 'Box size', log_aspect: 'Box aspect ratio', is_person: 'Class: person',
  is_vehicle: 'Class: vehicle', c_lap: 'Object sharpness', c_noise: 'Object noise', c_bright: 'Object brightness',
  c_contrast: 'Object contrast', c_edges: 'Object edge density', c_dark: 'Object underexposed', c_sat: 'Object overexposed',
  f_lap: 'Frame sharpness', f_noise: 'Frame noise', f_bright: 'Frame brightness', f_contrast: 'Frame contrast',
  f_block: 'Compression blockiness', rel_lap: 'Object vs scene sharpness', persist: 'Seen in recent frames',
  persist_iou: 'Stable position over time',
};

export function Results() {
  const [res, setRes] = useState<R | null>(null);
  const [gate, setGate] = useState<GateInfo | null>(null);
  const [error, setError] = useState('');
  const [op, setOp] = useState('');
  const [corr, setCorr] = useState('rain');

  useEffect(() => {
    api.results().then((r) => {
      setRes(r);
      setOp(Object.keys(r.operating_points)[0]);
    }).catch((e) => setError(e.message));
    api.gate().then(setGate).catch(() => undefined);
  }, []);

  const table = res && op ? res.operating_points[op] : null;
  const base = table?.yolo_conf;
  const phys = table?.physics_full;

  const sevData = useMemo(() => {
    if (!res) return [];
    const clean = res.per_condition.find((r) => r.corruption === 'clean');
    const rows = res.per_condition.filter((r) => r.corruption === corr).sort((a, b) => Number(a.severity) - Number(b.severity));
    return [clean, ...rows].filter(Boolean).map((r) => {
      const o: Record<string, number> = { severity: Number(r!.severity) };
      for (const s of SERIES) {
        o[`${s.key}_fp`] = Number(r![`${s.key}_fp_per_frame`]);
        o[`${s.key}_rec`] = 100 * Number(r![`${s.key}_recall`]);
      }
      return o;
    });
  }, [res, corr]);

  const unseenData = useMemo(
    () =>
      (res?.unseen ?? []).map((r) => ({
        name: CORRUPTION_LABELS[String(r.corruption)] ?? r.corruption,
        unconstrained: -100 * Number(r.fp_reduction_gate),
        physics: -100 * Number(r.fp_reduction_phys),
        keptU: 100 * Number(r.tp_kept_gate),
        keptP: 100 * Number(r.tp_kept_phys),
      })),
    [res],
  );

  if (error) return <ErrorBox error={`Could not load results: ${error}`} />;
  if (!res || !table || !base || !phys) return <p className="text-sm text-slate-400">Loading results…</p>;

  const fpCut = 1 - phys.fp / base.fp;
  const recallKept = phys.recall / base.recall;
  const corrs = Object.keys(CORRUPTION_LABELS).filter((c) => c !== 'clean');

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
        <Stat label="False alarms cut" value={pct(fpCut)} tone="good" hint="vs stock YOLO, same recall" />
        <Stat label="Real detections kept" value={pct(recallKept)} hint="of stock YOLO's" />
        <Stat
          label="Separation (AUROC)"
          value={res.ranking.physics_full?.auroc.toFixed(3) ?? '—'}
          tone="accent"
          hint={`YOLO confidence: ${res.ranking.yolo_conf.auroc.toFixed(3)}`}
        />
        <Stat label="Calibration error" value={res.ece_physics_full?.toFixed(3) ?? '—'} hint="ECE, lower is better" />
        <Stat
          label="Wrapper overhead"
          value={`${res.latency_ms['Wrapper: quality + temporal features']?.toFixed(1)} ms`}
          hint={`YOLO11n: ${res.latency_ms['YOLO11n inference (MPS)']?.toFixed(1)} ms`}
        />
      </div>

      <Card
        title="All methods on held-out videos"
        subtitle={`${res.info.videos} VIRAT videos · ${res.info.frames_per_cond} frames × ${res.info.n_corr * res.info.severities.length + 1} conditions · ${res.info.n_dets.toLocaleString()} candidate detections · leave-one-video-out`}
        right={
          <Segmented
            options={Object.keys(res.operating_points).map((k) => ({ value: k, label: k.startsWith('Main') ? 'Same recall as YOLO' : '95% of YOLO recall' }))}
            value={op}
            onChange={setOp}
          />
        }
      >
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="text-xs text-slate-400">
              <tr className="border-b border-slate-800">
                <th className="py-2 font-medium">Method</th>
                <th className="font-medium">Recall</th>
                <th className="font-medium">Precision</th>
                <th className="font-medium">False alarms / frame</th>
                <th className="font-medium">vs stock YOLO</th>
                <th className="font-medium">AUROC</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {Object.entries(table).map(([m, s]) => {
                const change = s.fp / base.fp - 1;
                const isDeployed = m === 'physics_full';
                return (
                  <tr key={m} className={isDeployed ? 'bg-sky-500/5' : ''}>
                    <td className="py-2.5 text-slate-200">
                      {METHOD_LABELS[m] ?? m} {isDeployed && <Pill tone="good">deployed</Pill>}
                    </td>
                    <td className="font-mono text-slate-300">{pct(s.recall)}</td>
                    <td className="font-mono text-slate-300">{pct(s.precision)}</td>
                    <td>
                      <div className="flex items-center gap-2">
                        <div className="h-1.5 w-24 rounded-full bg-slate-800">
                          <div className="h-1.5 rounded-full bg-rose-500/70" style={{ width: `${(100 * s.fp_per_frame) / base.fp_per_frame}%` }} />
                        </div>
                        <span className="font-mono text-slate-300">{s.fp_per_frame.toFixed(2)}</span>
                      </div>
                    </td>
                    <td className={`font-mono ${m === 'yolo_conf' ? 'text-slate-500' : change < -0.005 ? 'text-emerald-400' : 'text-slate-400'}`}>
                      {m === 'yolo_conf' ? '—' : `${(100 * change).toFixed(1)}%`}
                    </td>
                    <td className="font-mono text-slate-400">{res.ranking[m]?.auroc.toFixed(3)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-xs text-slate-500">
          Every gate's threshold is fixed on the training videos to keep the same share of real detections as stock YOLO, so fewer false alarms
          never comes from dropping real objects. The quality rule's best fitted strength was zero: image degradation alone doesn't separate real
          detections from hallucinations.
        </p>
      </Card>

      <PaperStudy />

      <RealStudy />

      <RealWeather />

      <Card
        title="Behaviour as conditions get worse"
        subtitle="Severity 0 = clean footage"
        right={<Segmented options={corrs.map((c) => ({ value: c, label: CORRUPTION_LABELS[c] }))} value={corr} onChange={setCorr} />}
      >
        <div className="grid gap-6 lg:grid-cols-2">
          <div>
            <div className="mb-2 text-xs font-medium text-slate-400">False alarms per frame</div>
            <div className="h-64">
              <ResponsiveContainer>
                <LineChart data={sevData} margin={{ left: -15, right: 10, top: 4 }}>
                  <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                  <XAxis dataKey="severity" stroke="#64748b" fontSize={11} />
                  <YAxis stroke="#64748b" fontSize={11} />
                  <Tooltip contentStyle={tooltipStyle} formatter={(v: number) => v.toFixed(2)} labelFormatter={(v) => `severity ${v}`} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  {SERIES.map((s) => (
                    <Line key={s.key} dataKey={`${s.key}_fp`} name={s.label} stroke={s.color} strokeDasharray={s.dash} strokeWidth={s.key === 'physics_full' ? 2.5 : 1.75} dot={{ r: 3 }} isAnimationActive={false} />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
          <div>
            <div className="mb-2 text-xs font-medium text-slate-400">Recall (%) of real objects</div>
            <div className="h-64">
              <ResponsiveContainer>
                <LineChart data={sevData} margin={{ left: -15, right: 10, top: 4 }}>
                  <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                  <XAxis dataKey="severity" stroke="#64748b" fontSize={11} />
                  <YAxis stroke="#64748b" fontSize={11} domain={[0, 100]} />
                  <Tooltip contentStyle={tooltipStyle} formatter={(v: number) => `${v.toFixed(1)}%`} labelFormatter={(v) => `severity ${v}`} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  {SERIES.map((s) => (
                    <Line key={s.key} dataKey={`${s.key}_rec`} name={s.label} stroke={s.color} strokeDasharray={s.dash} strokeWidth={s.key === 'physics_full' ? 2.5 : 1.75} dot={{ r: 3 }} isAnimationActive={false} />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
        <p className="mt-3 text-xs text-slate-500">
          The rule line sits exactly on stock YOLO. Recall collapsing at high severity (e.g. heavy rain, darkness) is the detector's limit: a filter
          can only remove alerts, never recover objects YOLO missed.
        </p>
      </Card>

      <div className="grid gap-5 lg:grid-cols-2">
        <Card
          title="Generalisation to a degradation never seen in training"
          subtitle="Change in false alarms vs stock YOLO (lower is better). Trained without that corruption and without the test video."
        >
          <div className="h-72">
            <ResponsiveContainer>
              <BarChart data={unseenData} margin={{ left: -10, right: 10, top: 4 }}>
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                <XAxis dataKey="name" stroke="#64748b" fontSize={11} interval={0} angle={-20} textAnchor="end" height={50} />
                <YAxis stroke="#64748b" fontSize={11} unit="%" />
                <Tooltip contentStyle={tooltipStyle} formatter={(v: number) => `${v > 0 ? '+' : ''}${v.toFixed(1)}%`} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <ReferenceLine y={0} stroke="#64748b" />
                <Bar dataKey="unconstrained" name="Unconstrained gate" fill="#93c5fd" isAnimationActive={false} />
                <Bar dataKey="physics" name="Physics-constrained gate" fill="#0ea5e9" isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-3 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="text-slate-400">
                <tr>
                  <th className="py-1 font-medium">Real detections kept vs YOLO</th>
                  {unseenData.map((u) => (
                    <th key={u.name} className="font-medium">{u.name}</th>
                  ))}
                </tr>
              </thead>
              <tbody className="font-mono">
                <tr>
                  <td className="py-1 font-sans text-slate-400">Unconstrained</td>
                  {unseenData.map((u) => (
                    <td key={u.name} className={Math.abs(u.keptU - 100) > 15 ? 'text-rose-300' : 'text-slate-300'}>{u.keptU.toFixed(0)}%</td>
                  ))}
                </tr>
                <tr>
                  <td className="py-1 font-sans text-slate-400">Physics</td>
                  {unseenData.map((u) => (
                    <td key={u.name} className={Math.abs(u.keptP - 100) > 15 ? 'text-rose-300' : 'text-slate-300'}>{u.keptP.toFixed(0)}%</td>
                  ))}
                </tr>
              </tbody>
            </table>
          </div>
          <p className="mt-3 text-xs text-slate-500">
            The unconstrained gate learned a shortcut ("noisy frame ⇒ trust more") and doubles false alarms on unseen sensor noise. Forcing degradation
            cues to only lower trust fixes this.
          </p>
        </Card>

        <Card title="What the deployed gate relies on" subtitle="Weight per standardized cue. Green raises trust, red lowers it, 0 = switched off by the physics constraint.">
          {gate ? (
            <div style={{ height: Math.max(300, gate.weights.length * 30) }}>
              <ResponsiveContainer>
                <BarChart data={gate.weights.map((w) => ({ ...w, name: FEATURE_NAMES[w.feature] ?? w.feature }))} layout="vertical" margin={{ left: 0, right: 16 }}>
                  <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" horizontal={false} />
                  <XAxis type="number" stroke="#64748b" fontSize={11} />
                  <YAxis type="category" dataKey="name" stroke="#94a3b8" fontSize={11} width={175} interval={0} />
                  <Tooltip contentStyle={tooltipStyle} formatter={(v: number) => v.toFixed(3)} />
                  <ReferenceLine x={0} stroke="#64748b" />
                  <Bar dataKey="weight" isAnimationActive={false}>
                    {gate.weights.map((w) => (
                      <Cell key={w.feature} fill={w.weight >= 0 ? '#10b981' : '#f43f5e'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <p className="text-sm text-slate-500">Gate not loaded.</p>
          )}
        </Card>
      </div>

      <Card title="Read these numbers with the limitations">
        <ul className="grid gap-2 text-sm text-slate-300 md:grid-cols-2">
          <li>• Ground truth is YOLO11x on the clean frame, not human labels.</li>
          <li>• Two of the three videos share a camera. Part of the gain comes from a scene-specific class prior (see the "no class prior" row).</li>
          <li>• Corruptions are synthetic. Real rain or night footage with human labels is the next test.</li>
          <li>• Latency was measured on an Apple M3 laptop, not an edge board.</li>
        </ul>
        <p className="mt-3 text-xs text-slate-500">Source: {res.source}/metrics.json. Regenerate with <code className="text-slate-400">python -m uaev.evaluate</code>.</p>
      </Card>
    </div>
  );
}
