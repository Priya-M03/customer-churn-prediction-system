import { Database, Sparkles } from 'lucide-react';
import CsvUploadPanel from '@/components/prediction/CsvUploadPanel';

export default function CsvPrediction() {
  return (
    <div className="space-y-6 animate-fadeIn">
      <div>
        <div className="mb-2 inline-flex items-center gap-2 rounded-full border border-signal/20 bg-signal-dark/70 px-3 py-1.5 text-[11px] font-semibold text-signal-bright">
          <Sparkles size={13} /> Batch AI analysis
        </div>
        <h2 className="font-display text-xl font-bold text-ink-900 sm:text-2xl">Upload Customer Dataset</h2>
      </div>
      <div className="flex items-center gap-3 rounded-2xl border border-surface-border bg-panel-raised p-4">
        <div className="grid h-10 w-10 shrink-0 place-items-center rounded-xl bg-primary-50 text-primary-600"><Database size={18} /></div>
        <div><p className="text-sm font-semibold text-ink-900">Dashboard upload workflow</p><p className="text-xs text-ink-500">This is the dedicated bulk-analysis flow. Individual Prediction stays focused on quick single-customer assessment.</p></div>
      </div>
      <div className="card p-5 sm:p-7"><CsvUploadPanel /></div>
    </div>
  );
}
