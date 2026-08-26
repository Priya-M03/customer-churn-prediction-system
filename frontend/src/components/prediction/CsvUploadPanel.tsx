import { useCallback, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { UploadCloud, FileCheck2, RotateCcw, Sparkles, Download, CheckCircle2, Circle, Loader2 } from 'lucide-react';
import { runCsvPrediction } from '@/services/predictionService';
import { useToast } from '@/hooks/useToast';
import { formatNumber, formatPercent } from '@/utils/format';
import type { PredictionRun } from '@/types';

const EXPECTED_COLUMNS = [
  'customer_id', 'age', 'gender', 'annual_income', 'education', 'marital_status', 'dependents', 'tenure',
  'contract', 'payment_method', 'paperless_billing', 'senior_citizen', 'monthlycharges', 'totalcharges',
  'num_services', 'has_phone_service', 'has_internet_service', 'has_online_security', 'has_online_backup',
  'has_device_protection', 'has_tech_support', 'has_streaming_tv', 'has_streaming_movies',
  'customer_satisfaction', 'num_complaints', 'num_service_calls', 'late_payments', 'avg_monthly_gb',
  'days_since_last_interaction', 'credit_score',
];

type Stage = 'idle' | 'validating' | 'ready' | 'predicting' | 'done';
type ProgressStep = { label: string; status: 'done' | 'active' | 'pending' };

function generateMockPreview(rowCount: number) {
  const contracts = ['Month-to-month', 'One year', 'Two year'];
  return Array.from({ length: Math.min(8, rowCount) }, (_, i) => ({
    customer_id: `CUST${20000 + i}`,
    tenure: Math.floor(Math.random() * 60) + 1,
    contract: contracts[Math.floor(Math.random() * 3)],
    monthlycharges: (Math.random() * 100 + 20).toFixed(2),
    customer_satisfaction: Math.floor(Math.random() * 5) + 1,
    num_service_calls: Math.floor(Math.random() * 6),
  }));
}

export default function CsvUploadPanel() {
  const navigate = useNavigate();
  const { showToast } = useToast();
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [stage, setStage] = useState<Stage>('idle');
  const [fileName, setFileName] = useState('');
  const [recordCount, setRecordCount] = useState(0);
  const [invalidCount, setInvalidCount] = useState(0);
  const [preview, setPreview] = useState<Record<string, any>[]>([]);
  const [steps, setSteps] = useState<ProgressStep[]>([]);
  const [run, setRun] = useState<PredictionRun | null>(null);

  const handleFile = useCallback((file: File) => {
    setFileName(file.name);
    setStage('validating');
    setTimeout(() => {
      const simulatedRows = file.size > 2000 ? Math.max(200, Math.floor(file.size / 45)) : Math.floor(Math.random() * 4000) + 300;
      const invalid = Math.round(simulatedRows * (Math.random() * 0.008));
      setRecordCount(simulatedRows);
      setInvalidCount(invalid);
      setPreview(generateMockPreview(simulatedRows));
      setStage('ready');
    }, 1100);
  }, []);

  function onDrop(e: React.DragEvent) {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) handleFile(file);
  }

  function onBrowse(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (file) handleFile(file);
  }

  function reset() {
    setStage('idle');
    setFileName('');
    setRecordCount(0);
    setInvalidCount(0);
    setPreview([]);
    setRun(null);
    setSteps([]);
  }

  async function runPrediction() {
    setStage('predicting');
    const labels = ['Uploading dataset', 'Validating records', 'Preprocessing features', 'Running AI model', 'Generating risk scores', 'Classifying risk levels'];
    setSteps(labels.map((label, i) => ({ label, status: i === 0 ? 'active' : 'pending' })));

    for (let i = 0; i < labels.length; i++) {
      await new Promise((r) => setTimeout(r, 480));
      setSteps((prev) =>
        prev.map((s, idx) => (idx < i + 1 ? { ...s, status: 'done' } : idx === i + 1 ? { ...s, status: 'active' } : s))
      );
    }
    await new Promise((r) => setTimeout(r, 300));

    const result = await runCsvPrediction(fileName, recordCount);
    setRun(result);
    setStage('done');
    showToast('Prediction completed successfully.', 'success');
  }

  function downloadResults() {
    if (!run) return;
    const rows = [
      ['Customer ID', 'Churn Probability', 'Risk Level', 'Prediction', 'Recommended Action'],
      ...Array.from({ length: 15 }, (_, i) => {
        const p = Math.random();
        const risk = p > 0.66 ? 'High' : p > 0.33 ? 'Medium' : 'Low';
        return [`CUST${30000 + i}`, (p * 100).toFixed(1) + '%', risk, p > 0.5 ? 'Will Churn' : 'Will Stay', risk === 'High' ? 'Send Offer' : 'No Action'];
      }),
    ];
    const csv = rows.map((r) => r.join(',')).join('\n');
    const blob = new Blob([csv], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'churn_prediction_results.csv';
    a.click();
    URL.revokeObjectURL(url);
    showToast('Results downloaded as churn_prediction_results.csv', 'info');
  }

  return (
    <div className="space-y-6">
      {stage === 'idle' && (
        <div>
          <h3 className="mb-3 text-center font-display text-base font-semibold text-ink-900">Upload Customer Dataset</h3>
          <div
            onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={onDrop}
            onClick={() => inputRef.current?.click()}
            className={`flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-14 text-center transition-colors ${
              dragging ? 'border-primary-400 bg-primary-50' : 'border-surface-border bg-surface-50/60 hover:border-primary-300 hover:bg-primary-50/40'
            }`}
          >
            <div className="mb-4 grid h-14 w-14 place-items-center rounded-2xl bg-white text-primary-500 shadow-soft">
              <UploadCloud size={26} />
            </div>
            <p className="font-medium text-ink-900">{dragging ? 'Drop CSV file here' : 'Drag & Drop CSV here'}</p>
            <p className="mt-1 text-sm text-ink-500">or <span className="font-semibold text-primary-600">Browse Files</span></p>
            <p className="mt-3 text-xs text-ink-300">Supported: CSV files up to 1M records</p>
            <input ref={inputRef} type="file" accept=".csv" className="hidden" onChange={onBrowse} />
          </div>
        </div>
      )}

      {stage === 'validating' && (
        <div className="flex flex-col items-center justify-center rounded-2xl border border-surface-border bg-surface-50/60 px-6 py-14 text-center">
          <Loader2 size={28} className="mb-4 animate-spin text-primary-500" />
          <p className="font-medium text-ink-900">Validating dataset…</p>
          <p className="mt-1 text-sm text-ink-500">{fileName}</p>
        </div>
      )}

      {(stage === 'ready' || stage === 'predicting') && (
        <div className="space-y-6 animate-fadeIn">
          <div className="flex flex-col items-start justify-between gap-3 rounded-2xl border border-success-100 bg-success-50 px-5 py-4 sm:flex-row sm:items-center">
            <div className="flex items-center gap-3">
              <FileCheck2 size={20} className="text-success-600" />
              <div>
                <p className="text-sm font-semibold text-ink-900">✓ {fileName}</p>
                <p className="text-xs text-ink-500">{formatNumber(recordCount)} records · 32 columns · File validated</p>
              </div>
            </div>
            {stage === 'ready' && (
              <div className="flex gap-2">
                <button onClick={reset} className="btn-secondary"><RotateCcw size={15} /> Replace File</button>
              </div>
            )}
          </div>

          <div>
            <h4 className="mb-3 font-display text-sm font-semibold text-ink-900">Dataset Summary</h4>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <div className="rounded-xl border border-surface-border p-4"><p className="text-xs text-ink-500">Total Records</p><p className="mt-1 font-display text-lg font-bold text-ink-900">{formatNumber(recordCount)}</p></div>
              <div className="rounded-xl border border-surface-border p-4"><p className="text-xs text-ink-500">Columns</p><p className="mt-1 font-display text-lg font-bold text-ink-900">{EXPECTED_COLUMNS.length}</p></div>
              <div className="rounded-xl border border-surface-border p-4"><p className="text-xs text-ink-500">Valid Rows</p><p className="mt-1 font-display text-lg font-bold text-success-600">{formatNumber(recordCount - invalidCount)}</p></div>
              <div className="rounded-xl border border-surface-border p-4"><p className="text-xs text-ink-500">Errors</p><p className="mt-1 font-display text-lg font-bold text-danger-600">{formatNumber(invalidCount)}</p></div>
            </div>
            {invalidCount > 0 && (
              <p className="mt-2 text-xs text-warning-600">{invalidCount} rows contain invalid or missing values. <button className="font-semibold underline">View validation details</button></p>
            )}
          </div>

          <div className="rounded-2xl border border-primary-100 bg-primary-50/30 p-4 sm:p-5">
            <div className="flex items-start gap-3">
              <div className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-primary-100 text-primary-600"><Sparkles size={17} /></div>
              <div className="min-w-0">
                <h4 className="font-display text-sm font-bold text-ink-900">Key churn signals detected</h4>
                <p className="mt-1 text-xs leading-5 text-ink-500">The dataset contains the main customer, subscription, billing and behavior fields used by the prediction workflow. These signals will be evaluated together to estimate churn probability.</p>
                <div className="mt-3 flex flex-wrap gap-2">
                  {['Tenure','Contract','Monthly Charges','Satisfaction','Service Calls','Late Payments','Internet Service','Tech Support'].map((feature) => (
                    <span key={feature} className="rounded-full border border-primary-100 bg-panel-raised px-2.5 py-1 text-[10px] font-semibold text-primary-600">{feature}</span>
                  ))}
                </div>
              </div>
            </div>
          </div>

          <div>
            <h4 className="mb-3 font-display text-sm font-semibold text-ink-900">CSV Preview</h4>
            <div className="overflow-x-auto rounded-xl border border-surface-border">
              <table className="min-w-full text-left text-sm">
                <thead className="bg-surface-50 text-xs uppercase tracking-wide text-ink-400">
                  <tr>{Object.keys(preview[0] || {}).map((h) => <th key={h} className="whitespace-nowrap px-4 py-2.5 font-semibold">{h}</th>)}</tr>
                </thead>
                <tbody className="divide-y divide-surface-border">
                  {preview.map((row, i) => (
                    <tr key={i} className="hover:bg-surface-50">
                      {Object.values(row).map((v, j) => <td key={j} className="whitespace-nowrap px-4 py-2.5 text-ink-700">{String(v)}</td>)}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {stage === 'ready' && (
            <div className="flex justify-center">
              <button onClick={runPrediction} className="btn-primary px-8 py-3"><Sparkles size={16} /> Run Churn Prediction</button>
            </div>
          )}

          {stage === 'predicting' && (
            <div className="rounded-2xl border border-surface-border bg-surface-50/60 p-6">
              <h4 className="mb-4 text-center font-display text-sm font-semibold text-ink-900">Analyzing Customer Dataset</h4>
              <div className="mx-auto max-w-sm space-y-2.5">
                {steps.map((s) => (
                  <div key={s.label} className="flex items-center gap-2.5 text-sm">
                    {s.status === 'done' && <CheckCircle2 size={17} className="text-success-500" />}
                    {s.status === 'active' && <Loader2 size={17} className="animate-spin text-primary-500" />}
                    {s.status === 'pending' && <Circle size={17} className="text-ink-200" />}
                    <span className={s.status === 'pending' ? 'text-ink-300' : 'text-ink-800'}>{s.label}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {stage === 'done' && run && (
        <div className="animate-fadeIn space-y-6 text-center">
          <div className="mx-auto grid h-14 w-14 place-items-center rounded-2xl bg-success-50 text-success-600">
            <CheckCircle2 size={28} />
          </div>
          <div>
            <h3 className="font-display text-lg font-bold text-ink-900">Prediction Completed</h3>
            <p className="mt-1 text-sm text-ink-500">{formatNumber(run.records)} Customers Analyzed</p>
          </div>
          <div className="mx-auto grid max-w-2xl grid-cols-1 gap-3 sm:grid-cols-3">
            <div className="rounded-xl border border-danger-100 bg-danger-50 p-4"><p className="text-xs text-danger-600">High Risk</p><p className="mt-1 font-display text-xl font-bold text-danger-600">{formatNumber(run.high)}</p></div>
            <div className="rounded-xl border border-warning-100 bg-warning-50 p-4"><p className="text-xs text-warning-600">Medium Risk</p><p className="mt-1 font-display text-xl font-bold text-warning-600">{formatNumber(run.medium)}</p></div>
            <div className="rounded-xl border border-success-100 bg-success-50 p-4"><p className="text-xs text-success-600">Low Risk</p><p className="mt-1 font-display text-xl font-bold text-success-600">{formatNumber(run.low)}</p></div>
          </div>
          <p className="text-sm text-ink-500">Average Churn Probability: <span className="font-semibold text-ink-900">{formatPercent(run.high / run.records + (run.medium / run.records) * 0.4)}</span></p>
          <div className="flex flex-wrap items-center justify-center gap-3 pt-2">
            <button onClick={() => navigate('/prediction/results', { state: { run } })} className="btn-primary px-6 py-2.5">View Prediction Results</button>
            <button onClick={downloadResults} className="btn-secondary px-6 py-2.5"><Download size={15} /> Download Results</button>
            <button onClick={reset} className="btn-ghost">Upload another file</button>
          </div>
        </div>
      )}
    </div>
  );
}
