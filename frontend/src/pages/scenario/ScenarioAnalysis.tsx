import { useEffect, useMemo, useState } from 'react';
import { ArrowRight, Gauge, SlidersHorizontal, Sparkles, ShieldCheck, TrendingDown } from 'lucide-react';
import { formatPercent, formatUSD } from '@/utils/format';
import type { Contract, PaymentMethod, RiskLevel, YesNo } from '@/types';

type Scenario = {
  monthlyCharges: number;
  tenureMonths: number;
  contract: Contract;
  paymentMethod: PaymentMethod;
  techSupport: YesNo;
  onlineSecurity: YesNo;
};

const CONTRACTS: Contract[] = ['Month-to-month', 'One year', 'Two year'];
const PAYMENTS: PaymentMethod[] = ['Credit Card', 'UPI', 'Net Banking', 'Debit Card'];
const YN: YesNo[] = ['Yes', 'No'];
const BASELINE: Scenario = {
  monthlyCharges: 95,
  tenureMonths: 6,
  contract: 'Month-to-month',
  paymentMethod: 'Credit Card',
  techSupport: 'No',
  onlineSecurity: 'No',
};

function scoreScenario(s: Scenario) {
  let score = 0.54;
  if (s.contract === 'Month-to-month') score += 0.23;
  if (s.contract === 'One year') score -= 0.10;
  if (s.contract === 'Two year') score -= 0.17;
  if (s.monthlyCharges >= 110) score += 0.10;
  else if (s.monthlyCharges >= 90) score += 0.05;
  else if (s.monthlyCharges < 60) score -= 0.06;
  if (s.tenureMonths < 12) score += 0.08;
  else if (s.tenureMonths >= 36) score -= 0.10;
  if (s.techSupport === 'Yes') score -= 0.06;
  if (s.onlineSecurity === 'Yes') score -= 0.05;
  if (s.paymentMethod === 'Credit Card') score -= 0.01;
  if (s.paymentMethod === 'UPI') score -= 0.02;
  return Math.max(0.03, Math.min(0.98, Number(score.toFixed(3))));
}

function levelFor(probability: number): RiskLevel {
  if (probability >= 0.7) return 'High';
  if (probability >= 0.4) return 'Medium';
  return 'Low';
}

function driversFor(s: Scenario) {
  const drivers = [
    { label: 'Month-to-month contract', value: s.contract === 'Month-to-month' ? 89 : s.contract === 'One year' ? 48 : 31 },
    { label: 'High monthly charges', value: Math.round(Math.min(94, Math.max(28, (s.monthlyCharges / 150) * 100))) },
    { label: 'Low tenure', value: Math.round(Math.max(18, 100 - (s.tenureMonths / 72) * 100)) },
    { label: 'No tech support', value: s.techSupport === 'No' ? 76 : 28 },
    { label: 'No online security', value: s.onlineSecurity === 'No' ? 68 : 24 },
  ];
  return drivers.sort((a, b) => b.value - a.value);
}

export default function ScenarioAnalysis() {
  const [scenario, setScenario] = useState<Scenario>(BASELINE);
  const [animated, setAnimated] = useState(0);
  const baseline = useMemo(() => scoreScenario(BASELINE), []);
  const current = useMemo(() => scoreScenario(scenario), [scenario]);
  const level = levelFor(current);
  const reduction = Number(((baseline - current) * 100).toFixed(1));
  const drivers = driversFor(scenario);

  useEffect(() => {
    const id = window.setTimeout(() => setAnimated(current), 80);
    return () => window.clearTimeout(id);
  }, [current]);

  const set = <K extends keyof Scenario>(key: K, value: Scenario[K]) => setScenario((s) => ({ ...s, [key]: value }));

  return (
    <div className="mx-auto max-w-[1250px] space-y-6">
      <div className="animate-rise">
        <div className="mb-2 inline-flex items-center gap-2 rounded-full border border-primary-500/20 bg-primary-50 px-3 py-1 text-[11px] font-semibold uppercase tracking-[.16em] text-primary-600">
          <Sparkles size={12} /> What-if simulator
        </div>
        <h1 className="font-display text-2xl font-bold text-ink-900 sm:text-3xl">Scenario Analysis</h1>
        <p className="mt-2 max-w-3xl text-sm leading-6 text-ink-500">Test retention scenarios before acting. Adjust a customer's profile and instantly see how the predicted churn risk changes.</p>
      </div>

      <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_390px]">
        <section className="card animate-rise p-6 sm:p-7">
          <div className="mb-7 flex items-center justify-between gap-4">
            <div>
              <h2 className="font-display text-base font-semibold text-ink-900">Customer Scenario</h2>
              <p className="mt-1 text-xs text-ink-500">Starting profile: a new, high-charge, month-to-month customer.</p>
            </div>
            <span className="hidden rounded-xl border border-line bg-panel-raised px-3 py-2 text-xs text-ink-400 sm:inline-flex">Live calculation</span>
          </div>

          <div className="space-y-7">
            <SliderField label="Monthly Charges" value={scenario.monthlyCharges} min={20} max={150} step={1} display={formatUSD(scenario.monthlyCharges)} onChange={(v) => set('monthlyCharges', v)} />
            <SliderField label="Tenure" value={scenario.tenureMonths} min={0} max={72} step={1} display={`${scenario.tenureMonths} months`} onChange={(v) => set('tenureMonths', v)} />
            <div className="grid gap-4 sm:grid-cols-2">
              <SelectField label="Contract" value={scenario.contract} options={CONTRACTS} onChange={(v) => set('contract', v as Contract)} />
              <SelectField label="Payment Method" value={scenario.paymentMethod} options={PAYMENTS} onChange={(v) => set('paymentMethod', v as PaymentMethod)} />
              <SelectField label="Tech Support" value={scenario.techSupport} options={YN} onChange={(v) => set('techSupport', v as YesNo)} />
              <SelectField label="Online Security" value={scenario.onlineSecurity} options={YN} onChange={(v) => set('onlineSecurity', v as YesNo)} />
            </div>
          </div>

          <div className="mt-8 rounded-2xl border border-line bg-panel-raised p-4">
            <div className="flex items-center gap-2 text-xs font-semibold text-ink-3"><SlidersHorizontal size={14} /> Retention levers</div>
            <div className="mt-3 grid gap-3 sm:grid-cols-3">
              <button onClick={() => setScenario((s) => ({ ...s, contract: 'Two year' }))} className="rounded-xl border border-line bg-panel p-3 text-left transition hover:-translate-y-0.5 hover:border-signal/50"><p className="text-xs font-semibold text-ink-1">Annual / 2-year plan</p><p className="mt-1 text-[11px] text-ink-3">Reduce commitment risk</p></button>
              <button onClick={() => setScenario((s) => ({ ...s, techSupport: 'Yes' }))} className="rounded-xl border border-line bg-panel p-3 text-left transition hover:-translate-y-0.5 hover:border-signal/50"><p className="text-xs font-semibold text-ink-1">Add tech support</p><p className="mt-1 text-[11px] text-ink-3">Improve service experience</p></button>
              <button onClick={() => setScenario((s) => ({ ...s, monthlyCharges: Math.max(20, s.monthlyCharges - 15) }))} className="rounded-xl border border-line bg-panel p-3 text-left transition hover:-translate-y-0.5 hover:border-signal/50"><p className="text-xs font-semibold text-ink-1">Lower monthly charge</p><p className="mt-1 text-[11px] text-ink-3">Model a retention discount</p></button>
            </div>
          </div>
        </section>

        <section className="card animate-rise p-6 sm:p-7">
          <div className="mb-5 flex items-center justify-between">
            <div><h2 className="font-display text-base font-semibold text-ink-900">Live Impact</h2><p className="mt-1 text-xs text-ink-500">Prediction updates as you change the scenario.</p></div>
            <span className="grid h-9 w-9 place-items-center rounded-xl bg-primary-50 text-primary-600"><Gauge size={17} /></span>
          </div>

          <RiskGauge probability={animated} level={level} />

          <div className="mt-6 grid grid-cols-[1fr_auto_1fr] items-center rounded-2xl border border-line bg-panel-raised p-4">
            <div className="text-center"><p className="text-[10px] font-semibold uppercase tracking-wider text-ink-3">Baseline</p><p className="mt-1 font-mono text-sm text-ink-2">{formatPercent(baseline)}</p></div>
            <ArrowRight size={15} className="text-ink-3" />
            <div className="text-center"><p className="text-[10px] font-semibold uppercase tracking-wider text-ink-3">Scenario</p><p className="mt-1 font-mono text-sm font-semibold text-ink-1">{formatPercent(current)}</p></div>
          </div>

          <div className={`mt-4 flex items-center justify-center gap-2 rounded-2xl border px-4 py-3 text-sm font-semibold ${reduction > 0 ? 'border-risk-low/30 bg-risk-low/10 text-risk-low' : reduction < 0 ? 'border-risk-high/30 bg-risk-high/10 text-risk-high' : 'border-line bg-panel-raised text-ink-2'}`}>
            {reduction > 0 ? <TrendingDown size={16} /> : <ShieldCheck size={16} />}
            {reduction > 0 ? `${reduction} pts lower churn risk` : reduction < 0 ? `${Math.abs(reduction)} pts higher churn risk` : 'No change from baseline'}
          </div>

          <div className="mt-6">
            <p className="mb-3 text-[11px] font-semibold uppercase tracking-wider text-ink-3">Remaining risk factors</p>
            <div className="space-y-3">
              {drivers.map((driver) => (
                <div key={driver.label}>
                  <div className="mb-1.5 flex justify-between text-xs"><span className="text-ink-2">{driver.label}</span><span className="font-mono text-ink-3">{driver.value}%</span></div>
                  <div className="h-1.5 overflow-hidden rounded-full bg-panel"><div className="h-full rounded-full bg-gradient-to-r from-signal-dark to-signal-bright transition-all duration-700" style={{ width: `${driver.value}%` }} /></div>
                </div>
              ))}
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}

function RiskGauge({ probability, level, size = 172 }: { probability: number; level: RiskLevel; size?: number }) {
  const colors: Record<RiskLevel, string> = { High: '#D47F8B', Medium: '#D2AA63', Low: '#70B89D' };
  const color = colors[level];
  const stroke = 11;
  const r = (size - stroke) / 2;
  const c = 2 * Math.PI * r;
  const offset = c * (1 - probability);
  return <div className="relative mx-auto" style={{ width: size, height: size }}>
    <svg width={size} height={size} className="-rotate-90">
      <circle cx={size/2} cy={size/2} r={r} fill="none" stroke="#293531" strokeWidth={stroke} />
      <circle cx={size/2} cy={size/2} r={r} fill="none" stroke={color} strokeWidth={stroke} strokeLinecap="round" strokeDasharray={c} strokeDashoffset={offset} style={{ transition:'stroke-dashoffset 900ms cubic-bezier(.16,1,.3,1)', filter:`drop-shadow(0 0 9px ${color}66)` }} />
    </svg>
    <div className="absolute inset-0 flex flex-col items-center justify-center"><span className="font-display text-4xl font-bold text-ink-900">{Math.round(probability*100)}%</span><span className="mt-1 text-[11px] font-semibold uppercase tracking-wider" style={{color}}>{level} risk</span></div>
  </div>;
}

function SliderField({label,value,min,max,step,display,onChange}:{label:string;value:number;min:number;max:number;step:number;display:string;onChange:(v:number)=>void}) {
  return <label className="block"><div className="flex items-center justify-between"><span className="text-xs text-ink-3">{label}</span><span className="font-mono text-xs text-ink-1">{display}</span></div><input type="range" min={min} max={max} step={step} value={value} onChange={(e)=>onChange(Number(e.target.value))} className="mt-3 w-full" /></label>;
}

function SelectField<T extends string>({label,value,options,onChange}:{label:string;value:T;options:readonly T[];onChange:(v:T)=>void}) {
  return <label className="block"><span className="text-xs text-ink-3">{label}</span><select value={value} onChange={(e)=>onChange(e.target.value as T)} className="mt-2 w-full rounded-xl border border-line bg-panel-raised px-3 py-2.5 text-sm text-ink-1 outline-none transition focus:border-signal/50">{options.map((o)=><option key={o} value={o}>{o}</option>)}</select></label>;
}
