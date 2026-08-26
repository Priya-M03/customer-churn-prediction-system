import { useNavigate } from 'react-router-dom';
import { UploadCloud, FileSpreadsheet } from 'lucide-react';

export default function DashboardCsvCard() {
  const navigate = useNavigate();

  return (
    <div className="card flex h-full flex-col justify-between p-5">
      <div>
        <div className="mb-3 flex items-center gap-2.5">
          <div className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-primary-50 text-primary-600">
            <FileSpreadsheet size={17} />
          </div>
          <h3 className="font-display text-sm font-semibold text-ink-900">Upload Customer Data</h3>
        </div>
        <p className="text-sm leading-relaxed text-ink-500">
          Analyze multiple customers at once with AI-powered churn prediction.
        </p>
      </div>

      <div
        onClick={() => navigate('/prediction/upload')}
        className="group mt-5 flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-surface-border bg-surface-50/60 px-4 py-7 text-center transition-colors hover:border-primary-300 hover:bg-primary-50/40"
      >
        <div className="mb-2.5 grid h-10 w-10 place-items-center rounded-xl bg-white text-primary-500 shadow-soft transition-transform group-hover:scale-105">
          <UploadCloud size={18} />
        </div>
        <button className="btn-primary px-4 py-2 text-xs" onClick={(e) => { e.stopPropagation(); navigate('/prediction/upload'); }}>
          Upload CSV
        </button>
        <p className="mt-2.5 text-xs text-ink-300">CSV · Up to 1M records</p>
      </div>
    </div>
  );
}
