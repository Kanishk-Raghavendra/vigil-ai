import { useEffect, useMemo, useState } from 'react';
import { api, PaperMethod, PaperStudy as PS } from '../api';
import { Card, Pill, Segmented } from './ui';

const ORDER = [
  'class_calibrated', 'track_confirm', 'metadetect',
  'combo_lr', 'combo_gbm', 'ours', 'ours_track_only', 'ours_quality_only', 'ours_unconstrained', 'ours_plus_class',
];
const PROPOSED = 'combo_lr';
const NAMES: Record<string, string> = {
  yolo_default: 'Stock YOLO (conf ≥ 0.25)',
  tuned_conf: 'Tuned confidence threshold',
  class_calibrated: 'Per-class calibrated confidence',
  track_confirm: 'Track confirmation (k hits)',
  metadetect: 'MetaDetect-style meta-classifier',
  combo_lr: 'Ours (UAEV): physics LR, invariant + box cues',
  combo_gbm: 'Ablation · UAEV cues, boosted trees',
  ours: 'Ablation · invariant cues only (no box cues)',
  ours_track_only: 'Ablation · tracker evidence only',
  ours_quality_only: 'Ablation · image evidence only',
  ours_unconstrained: 'Ablation · invariant, no sign constraints',
  ours_plus_class: 'Ablation · invariant + class prior',
};
const signed = (x: number) => `${x > 0 ? '+' : ''}${(100 * x).toFixed(1)}%`;
const pretty = (run: string) =>
  run.replace('aau_', 'AAU RainSnow · ').replace('mot17_', 'MOT17 · ').replace('yolo11n', 'YOLO11n').replace('yolov8n', 'YOLOv8n');

function Row({ name, m, isBase }: { name: string; m: PaperMethod; isBase?: boolean }) {
  const ours = name === PROPOSED;
  const fair = (m.recall_change ?? 0) > -0.03;
  const ci = m.fp_change_ci95;
  const significant = ci && ci[1] < 0;
  return (
    <tr className={ours ? 'bg-sky-500/5' : ''}>
      <td className={`py-2 ${name.startsWith('ours') || name === 'combo_gbm' ? 'pl-4 text-slate-400' : 'text-slate-200'}`}>
        {NAMES[name] ?? name} {ours && <Pill tone="good">ours</Pill>}
      </td>
      <td className="font-mono text-slate-300">{(100 * m.recall).toFixed(1)}%</td>
      <td className="font-mono text-slate-300">{m.fp_per_frame.toFixed(3)}</td>
      <td className="font-mono text-slate-300">{m.auroc.toFixed(3)}</td>
      <td className={`font-mono ${isBase ? 'text-slate-500' : significant ? 'text-emerald-400' : (m.fp_change ?? 0) > 0 ? 'text-rose-300' : 'text-slate-300'}`}>
        {isBase ? 'baseline' : `${signed(m.fp_change ?? 0)}`}
        {ci && !isBase && <span className="ml-1 text-xs text-slate-500">[{signed(ci[0])}, {signed(ci[1])}]</span>}
      </td>
      <td className={`font-mono ${isBase ? 'text-slate-500' : (m.fp_change_equal_tp ?? 0) < -0.005 ? 'text-emerald-400' : (m.fp_change_equal_tp ?? 0) > 0.005 ? 'text-rose-300' : 'text-slate-400'}`}>
        {isBase ? '—' : signed(m.fp_change_equal_tp ?? 0)}
        {!isBase && (m as PaperMethod & { fp_change_equal_tp_ci95?: [number, number] }).fp_change_equal_tp_ci95 && (
          <span className="ml-1 text-xs text-slate-500">
            [{signed((m as PaperMethod & { fp_change_equal_tp_ci95: [number, number] }).fp_change_equal_tp_ci95[0])},{' '}
            {signed((m as PaperMethod & { fp_change_equal_tp_ci95: [number, number] }).fp_change_equal_tp_ci95[1])}]
          </span>
        )}
      </td>
      <td className={`font-mono ${isBase ? 'text-slate-500' : fair ? 'text-slate-300' : 'text-amber-300'}`}>
        {isBase ? '—' : signed(m.recall_change ?? 0)}
        {!isBase && !fair && ' ⚠'}
      </td>
    </tr>
  );
}

/** Publication study: baselines + ablations on two real datasets and two detectors. */
export function PaperStudy() {
  const [p, setP] = useState<PS | null>(null);
  const [run, setRun] = useState('');
  const [lab, setLab] = useState('strict');
  const [view, setView] = useState<'logo' | 'transfer'>('logo');
  const [tk, setTk] = useState('');

  useEffect(() => {
    api.paper().then((r) => {
      setP(r);
      const runs = Object.keys(r.runs);
      setRun(runs.find((x) => x.startsWith('aau_yolo11n')) ?? runs[0] ?? '');
      setTk(Object.keys(r.transfer ?? {})[0] ?? '');
    }).catch(() => undefined);
  }, []);

  const res = useMemo(() => {
    if (!p) return null;
    if (view === 'transfer') return p.transfer?.[tk] ?? null;
    return p.runs[run]?.logo[lab] ?? p.runs[run]?.logo.strict ?? null;
  }, [p, run, lab, view, tk]);

  if (!p || !Object.keys(p.runs).length) return null;
  const labs = Object.keys(p.runs[run]?.logo ?? {});
  const anat = p.runs[run]?.error_anatomy ?? {};
  const anatTotal = Object.values(anat).reduce((a, b) => a + b, 0);

  return (
    <Card
      title="Publication study: baselines and ablations on two real datasets × two detectors"
      subtitle="Human labels only. Leave-one-site-out (AAU: intersection, MOT17: sequence). Every threshold is fixed on training sites at stock YOLO's recall. False alarms are relative to a tuned confidence threshold, with 95% bootstrap CIs."
      right={<Segmented options={[{ value: 'logo', label: 'Unseen sites' }, { value: 'transfer', label: 'Cross-dataset' }]} value={view} onChange={(v) => setView(v as 'logo' | 'transfer')} />}
    >
      <div className="mb-4 flex flex-wrap items-center gap-3">
        {view === 'logo' ? (
          <>
            <Segmented options={Object.keys(p.runs).map((r) => ({ value: r, label: pretty(r) }))} value={run} onChange={setRun} />
            {labs.length > 1 && (
              <Segmented options={labs.map((l) => ({ value: l, label: l === 'merged' ? 'Car/truck/bus merged' : 'Strict classes' }))} value={lab} onChange={setLab} />
            )}
          </>
        ) : (
          <Segmented options={Object.keys(p.transfer ?? {}).map((k) => ({ value: k, label: k.split('_').join(' ').replace('aau', 'AAU').replace('mot17', 'MOT17') }))} value={tk} onChange={setTk} />
        )}
      </div>
      {res ? (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="text-xs text-slate-400">
              <tr className="border-b border-slate-800">
                <th className="py-2 font-medium">Method</th>
                <th className="font-medium">Recall</th>
                <th className="font-medium">FP / frame</th>
                <th className="font-medium">AUROC</th>
                <th className="font-medium">False alarms [95% CI]</th>
                <th className="font-medium">At equal TPs</th>
                <th className="font-medium">Recall vs baseline</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {res.yolo_default && <Row name="yolo_default" m={res.yolo_default} isBase />}
              {res.tuned_conf && <Row name="tuned_conf" m={res.tuned_conf} isBase />}
              {ORDER.filter((m) => res[m]).map((m) => <Row key={m} name={m} m={res[m]} />)}
            </tbody>
          </table>
          <p className="mt-2 text-xs text-slate-500">
            "False alarms" uses each method's own threshold, fixed on training data (green = 95% CI entirely below zero). "At equal TPs" is threshold-free: false
            alarms when every method keeps the baseline's number of real detections. ⚠ = recall more than 3% below the baseline, so not a fair win.
            {view === 'transfer' && ' Across datasets thresholds do not transfer (large recall swings): read the equal-TP column.'}
            {view === 'logo' && anatTotal > 0 && (
              <> Stock-YOLO false alarms on this run: {Object.entries(anat).map(([k, v]) => `${k.replace('_', ' ')} ${(100 * v / anatTotal).toFixed(0)}%`).join(' · ')}.</>
            )}
          </p>
        </div>
      ) : (
        <p className="text-sm text-slate-500">No data for this selection.</p>
      )}
    </Card>
  );
}
