import { useState, FormEvent } from 'react';
import { Sparkles, Info, UserRound, RadioTower, CreditCard, Activity, ShieldCheck } from 'lucide-react';
import { predictIndividual } from '@/services/customerService';
import type { Customer } from '@/types';

interface Props {
  onComplete: (customer: Customer) => void;
}

// The prediction service still receives the complete customer shape. The UI only
// exposes the compact set of high-signal fields needed for a quick manual prediction.
const initial = {
  customerId: '', age: '35', gender: 'Male', education: "Bachelor's", maritalStatus: 'Single', dependents: '0',
  tenureMonths: '12', contract: 'Month-to-month', paymentMethod: 'Credit Card', paperlessBilling: 'Yes',
  internetService: 'Fiber', phoneService: 'Yes', onlineSecurity: 'No', onlineBackup: 'No', deviceProtection: 'No',
  techSupport: 'No', streamingTv: 'No', streamingMovies: 'No', annualIncome: '600000', monthlyCharges: '69.90',
  totalCharges: '838.80', satisfaction: '3', complaints: '0', serviceCalls: '1', latePayments: '0',
  avgMonthlyGb: '45', daysSinceLastInteraction: '5', creditScore: '700',
};

function Field({ label, children, hint }: { label: string; children: React.ReactNode; hint?: string }) {
  return (
    <div className="min-w-0">
      <div className="mb-1.5 flex items-center justify-between gap-2">
        <label className="label-text !mb-0">{label}</label>
        {hint && <span className="text-[10px] text-ink-400">{hint}</span>}
      </div>
      {children}
    </div>
  );
}

function Group({ icon, title, description, children }: { icon: React.ReactNode; title: string; description: string; children: React.ReactNode }) {
  return (
    <section className="rounded-2xl border border-surface-border bg-surface-50/55 p-4 sm:p-5">
      <div className="mb-4 flex items-start gap-3">
        <div className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-primary-50 text-primary-600">{icon}</div>
        <div>
          <h3 className="font-display text-sm font-bold text-ink-900">{title}</h3>
          <p className="mt-0.5 text-xs text-ink-500">{description}</p>
        </div>
      </div>
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">{children}</div>
    </section>
  );
}

export default function IndividualForm({ onComplete }: Props) {
  const [form, setForm] = useState(initial);
  const [loading, setLoading] = useState(false);

  const set = (key: keyof typeof initial) => (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) =>
    setForm((f) => ({ ...f, [key]: e.target.value }));

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setLoading(true);
    const result = await predictIndividual({
      customerId: form.customerId || undefined,
      age: Number(form.age), gender: form.gender as Customer['gender'], education: form.education,
      maritalStatus: form.maritalStatus, dependents: Number(form.dependents), tenureMonths: Number(form.tenureMonths),
      contract: form.contract as Customer['contract'], paymentMethod: form.paymentMethod as Customer['paymentMethod'],
      paperlessBilling: form.paperlessBilling as 'Yes' | 'No', internetService: form.internetService as Customer['internetService'],
      phoneService: form.phoneService as 'Yes' | 'No', onlineSecurity: form.onlineSecurity as 'Yes' | 'No',
      onlineBackup: form.onlineBackup as 'Yes' | 'No', deviceProtection: form.deviceProtection as 'Yes' | 'No',
      techSupport: form.techSupport as 'Yes' | 'No', streamingTv: form.streamingTv as 'Yes' | 'No',
      streamingMovies: form.streamingMovies as 'Yes' | 'No', annualIncome: Number(form.annualIncome),
      monthlyCharges: Number(form.monthlyCharges), totalCharges: Number(form.totalCharges), satisfaction: Number(form.satisfaction),
      complaints: Number(form.complaints), serviceCalls: Number(form.serviceCalls), latePayments: Number(form.latePayments),
      avgMonthlyGb: Number(form.avgMonthlyGb), daysSinceLastInteraction: Number(form.daysSinceLastInteraction), creditScore: Number(form.creditScore),
    });
    setLoading(false);
    onComplete(result);
  }

  const yesNo = (val: string, onChange: any) => (
    <select value={val} onChange={onChange} className="input-field"><option>Yes</option><option>No</option></select>
  );

  return (
    <form onSubmit={handleSubmit} className="space-y-5">
      <div className="rounded-2xl border border-primary-100 bg-primary-50/40 p-4">
        <div className="flex items-start gap-3">
          <div className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-primary-100 text-primary-600"><Info size={17} /></div>
          <div>
            <p className="text-sm font-semibold text-ink-900">Quick individual prediction</p>
            <p className="mt-1 text-xs leading-5 text-ink-500">Enter the key customer, subscription, billing and behavior signals. The remaining model inputs use safe defaults behind the scenes, keeping this form fast and focused.</p>
          </div>
        </div>
      </div>

      <Group icon={<UserRound size={17} />} title="Customer profile" description="Basic context used to personalize the risk prediction.">
        <Field label="Customer ID" hint="optional"><input value={form.customerId} onChange={set('customerId')} placeholder="e.g. CUST12345" className="input-field" /></Field>
        <Field label="Age"><input type="number" min={18} value={form.age} onChange={set('age')} className="input-field" /></Field>
        <Field label="Gender"><select value={form.gender} onChange={set('gender')} className="input-field"><option>Male</option><option>Female</option><option>Other</option></select></Field>
      </Group>

      <Group icon={<RadioTower size={17} />} title="Subscription signals" description="The strongest operational context for understanding customer commitment and service usage.">
        <Field label="Tenure (months)"><input type="number" min={0} value={form.tenureMonths} onChange={set('tenureMonths')} className="input-field" /></Field>
        <Field label="Contract"><select value={form.contract} onChange={set('contract')} className="input-field"><option>Month-to-month</option><option>One year</option><option>Two year</option></select></Field>
        <Field label="Internet Service"><select value={form.internetService} onChange={set('internetService')} className="input-field"><option>Fiber</option><option>DSL</option><option>None</option></select></Field>
        <Field label="Tech Support">{yesNo(form.techSupport, set('techSupport'))}</Field>
        <Field label="Online Security">{yesNo(form.onlineSecurity, set('onlineSecurity'))}</Field>
      </Group>

      <Group icon={<CreditCard size={17} />} title="Billing signals" description="Charges and payment behavior help the model estimate commercial churn pressure.">
        <Field label="Payment Method"><select value={form.paymentMethod} onChange={set('paymentMethod')} className="input-field"><option>Credit Card</option><option>UPI</option><option>Net Banking</option><option>Debit Card</option></select></Field>
        <Field label="Monthly Charges"><input type="number" step="0.01" value={form.monthlyCharges} onChange={set('monthlyCharges')} className="input-field" /></Field>
        <Field label="Late Payments"><input type="number" min={0} value={form.latePayments} onChange={set('latePayments')} className="input-field" /></Field>
      </Group>

      <Group icon={<Activity size={17} />} title="Customer behavior" description="Recent satisfaction and support activity can reveal early churn signals.">
        <Field label="Satisfaction (1–5)"><input type="number" min={1} max={5} value={form.satisfaction} onChange={set('satisfaction')} className="input-field" /></Field>
        <Field label="Service Calls"><input type="number" min={0} value={form.serviceCalls} onChange={set('serviceCalls')} className="input-field" /></Field>
        <Field label="Days Since Last Interaction"><input type="number" min={0} value={form.daysSinceLastInteraction} onChange={set('daysSinceLastInteraction')} className="input-field" /></Field>
      </Group>

      <div className="flex flex-col gap-3 rounded-2xl border border-surface-border bg-panel-raised p-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-center gap-3">
          <div className="grid h-9 w-9 place-items-center rounded-xl bg-signal-dark text-signal-bright"><ShieldCheck size={17} /></div>
          <div><p className="text-sm font-semibold text-ink-900">AI risk assessment</p><p className="text-xs text-ink-500">Prediction returns probability, risk level and recommended retention action.</p></div>
        </div>
        <button type="submit" disabled={loading} className="btn-primary shrink-0 px-6 py-3">
          {loading ? <><span className="h-4 w-4 animate-spin rounded-full border-2 border-white/40 border-t-white" /> Analyzing…</> : <><Sparkles size={16} /> Predict Churn Risk</>}
        </button>
      </div>
    </form>
  );
}
