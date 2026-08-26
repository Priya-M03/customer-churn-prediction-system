import { useNavigate } from 'react-router-dom';
import { PlusCircle, UploadCloud, Search, History, ShieldAlert } from 'lucide-react';

const ACTIONS = [
  { label: 'New Prediction', icon: PlusCircle, to: '/prediction/new', tone: 'text-primary-600 bg-primary-50' },
  { label: 'Upload CSV', icon: UploadCloud, to: '/prediction/upload', tone: 'text-secondary-600 bg-secondary-50' },
  { label: 'Search Customer', icon: Search, to: '/customers/search', tone: 'text-success-600 bg-success-50' },
  { label: 'Prediction History', icon: History, to: '/prediction/history', tone: 'text-warning-600 bg-warning-50' },
  { label: 'Retention', icon: ShieldAlert, to: '/retention', tone: 'text-danger-600 bg-danger-50' },
];

export default function QuickActions() {
  const navigate = useNavigate();
  return (
    <div className="card p-5">
      <h3 className="mb-4 font-display text-sm font-semibold text-ink-900">Quick Actions</h3>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
        {ACTIONS.map((a) => (
          <button
            key={a.label}
            onClick={() => navigate(a.to)}
            className="flex flex-col items-center gap-2.5 rounded-xl border border-surface-border px-3 py-4 text-center transition-all hover:-translate-y-0.5 hover:border-primary-200 hover:shadow-soft"
          >
            <span className={`grid h-10 w-10 place-items-center rounded-xl ${a.tone}`}>
              <a.icon size={18} />
            </span>
            <span className="text-xs font-medium leading-tight text-ink-700">{a.label}</span>
          </button>
        ))}
      </div>
    </div>
  );
}
