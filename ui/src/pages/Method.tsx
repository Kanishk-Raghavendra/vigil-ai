import { ArrowRight, Camera, Gauge, ScanSearch, ShieldCheck, Timer } from 'lucide-react';
import { Card } from '../components/ui';

const steps = [
  { icon: Camera, title: 'Edge camera frame', body: 'CCTV frame, optionally degraded (low light, noise, blur, compression, rain, fog).' },
  { icon: ScanSearch, title: 'YOLO11n', body: 'Unmodified detector proposes boxes with confidences. No retraining.' },
  { icon: Gauge, title: 'Evidence', body: 'Per box: sharpness, sensor noise, contrast, exposure, codec blockiness, box geometry; per frame: global quality.' },
  { icon: Timer, title: 'Temporal persistence', body: 'Was a same-class box at this position in the last 4 frames? Hallucinations flicker.' },
  { icon: ShieldCheck, title: 'Physics-constrained gate', body: 'Logistic trust score. Degradation cues may only lower trust. Output: alert or suppress, with a reason.' },
];

const findings = [
  ['Image quality alone does not work', 'A "suppress when degraded" rule fitted to zero strength: degradation hurts real detections and hallucinations alike.'],
  ['Combined evidence does', 'The learned gate cuts false alarms by about 40% at the same recall as stock YOLO, on videos it never saw.'],
  ['Unconstrained learning finds shortcuts', 'It learned "noisy frame ⇒ trust more" and doubled false alarms on unseen noise. The sign constraint fixes this for about 4 points of in-distribution gain.'],
  ['A real hallucination mode', 'In rain, YOLO11n relabels parked cars as "boats". The wrapper removes most of these alerts.'],
  ['The limit', 'At extreme darkness YOLO finds almost nothing. A filter can remove alerts, never recover missed objects.'],
  ['Synthetic results overstate the real benefit', 'On real rain and snow (AAU RainSnow, human labels) the synthetic-trained gate was worse than stock YOLO: synthetic corruptions don\'t teach real weather.'],
  ['What generalises: camera-invariant cues from real footage', 'Quality relative to the frame and the camera\'s own baseline, plus tracking, trained on 6 intersections: −25.5% false alarms (95% CI −42% to −13%) at equal recall on the 7th.'],
  ['Most real false alarms sit on real objects', 'Wrong class 45%, badly placed boxes 21%, hallucinations 34%. The gate removes 62% of the hallucinations; the rest need a better detector.'],
];

export function Method() {
  return (
    <div className="space-y-5">
      <Card title="Pipeline" subtitle="A post-hoc wrapper: sits after any detector and runs on CPU in a few milliseconds">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-stretch">
          {steps.map((s, i) => (
            <div key={s.title} className="flex flex-1 items-center gap-3">
              <div className="h-full flex-1 rounded-xl border border-slate-800 bg-slate-950/60 p-4">
                <s.icon className="text-sky-400" size={20} />
                <div className="mt-2 text-sm font-semibold text-slate-100">{s.title}</div>
                <p className="mt-1 text-xs leading-relaxed text-slate-400">{s.body}</p>
              </div>
              {i < steps.length - 1 && <ArrowRight className="hidden shrink-0 text-slate-600 lg:block" size={18} />}
            </div>
          ))}
        </div>
      </Card>

      <div className="grid gap-5 lg:grid-cols-2">
        <Card title="Evaluation protocol">
          <dl className="space-y-3 text-sm">
            {[
              ['Data', 'VIRAT Ground CCTV with 7 synthetic corruptions × 3 severities, plus AAU RainSnow: 22 real rain/snow clips from 7 intersections with human labels.'],
              ['Ground truth', 'YOLO11x at 1280 px on the clean frame. Confident boxes are objects; uncertain ones (0.15–0.40) are ignored.'],
              ['Split', 'Leave-one-video-out (VIRAT) and leave-one-intersection-out (AAU): every number comes from footage the gate never trained on.'],
              ['Fairness', 'Thresholds chosen on training videos to match stock YOLO\'s recall. Fewer false alarms can\'t come from dropping real objects.'],
              ['Generalisation', 'Train without one corruption type, test only on it.'],
            ].map(([k, v]) => (
              <div key={k} className="grid grid-cols-[110px_1fr] gap-3">
                <dt className="font-medium text-slate-400">{k}</dt>
                <dd className="text-slate-300">{v}</dd>
              </div>
            ))}
          </dl>
        </Card>
        <Card title="Key findings">
          <ol className="space-y-3">
            {findings.map(([t, b], i) => (
              <li key={t} className="flex gap-3">
                <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-sky-500/15 font-mono text-[11px] text-sky-300">{i + 1}</span>
                <div>
                  <div className="text-sm font-medium text-slate-100">{t}</div>
                  <p className="text-xs leading-relaxed text-slate-400">{b}</p>
                </div>
              </li>
            ))}
          </ol>
        </Card>
      </div>

      <div className="grid gap-5 lg:grid-cols-2">
        <Card title="Related work to cite">
          <ul className="space-y-2 text-sm text-slate-300">
            <li>• <b>MetaDetect</b> (Schubert et al., 2021): meta-classifiers that predict false-positive detections from box features.</li>
            <li>• <b>Time-dynamic MetaDetect</b>: adds temporal features across video frames.</li>
            <li>• <b>Benchmarking robustness in object detection</b> (Michaelis et al., 2019): COCO-C corruption protocol.</li>
            <li>• <b>Immerkær (1996)</b>: fast noise-variance estimation used for the noise cue.</li>
          </ul>
          <p className="mt-3 text-xs text-slate-500">
            Contribution relative to these: the negative result for quality-only gating, and sign-constrained gating that stays reliable on unseen degradations.
          </p>
        </Card>
        <Card title="Reproduce">
          <pre className="overflow-x-auto rounded-lg bg-slate-950 p-3 text-xs leading-relaxed text-slate-300">{`python -m uaev.extract --videos data/VIRAT_*.mp4 --out results/uaev
python -m uaev.evaluate --data results/uaev
python -m uaev.real_eval coco --images data/aau_rainsnow \\
  --ann data/aau_rainsnow/aauRainSnow-rgb.json --video-context --width 0
python -m uaev.real_study
python -m uaev.api          # this app, http://localhost:8000
python -m pytest -q tests/test_uaev.py`}</pre>
        </Card>
      </div>
    </div>
  );
}
