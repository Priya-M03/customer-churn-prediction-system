import { useEffect, useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { History, CheckCircle2, XCircle, Loader2, Users, ShieldAlert, Clock } from 'lucide-react';
import { getPredictionHistory, getPredictionHistorySummary } from '@/services/predictionService';
import type { PredictionRun } from '@/types';
import { SkeletonCard, SkeletonRow } from '@/components/common/Skeleton';
import EmptyState from '@/components/common/EmptyState';
import { formatDateTime, formatNumber, timeAgo } from '@/utils/format';

const STATUS_STYLE: Record<PredictionRun['status'], string> = {
  Completed: 'bg-success-50 text-success-600',
  Failed: 'bg-danger-50 text-danger-600',
  Processing: 'bg-warning-50 text-warning-600',
};
const STATUS_ICON = { Completed: CheckCircle2, Failed: XCircle, Processing: Loader2 };

export default function PredictionHistory() {
  const navigate = useNavigate();
  const [runs, setRuns] = useState<PredictionRun[]>([]);
  const [summary, setSummary] = useState<Awaited<ReturnType<typeof getPredictionHistorySummary>> | null>(null);
  const [loading, setLoading] = useState(true);
  const [typeFilter, setTypeFilter] = useState('All');
  const [statusFilter, setStatusFilter] = useState('All');

  useEffect(() => {
    (async () => {
      setLoading(true);
      const [r, s] = await Promise.all([getPredictionHistory(), getPredictionHistorySummary()]);
      setRuns(r);
      setSummary(s);
      setLoading(false);
    })();
  }, []);

  const filtered = useMemo(() => {
    return runs.filter((r) => (typeFilter === 'All' || r.type === typeFilter) && (statusFilter === 'All' || r.status === statusFilter));
  }, [runs, typeFilter, statusFilter]);

  return (
    <div className="space-y-6">
      <div>
        <h2 className="font-display text-xl font-bold text-ink-900 sm:text-2xl">Prediction History</h2>
        <p className="mt-1 text-sm text-ink-500">All previous prediction runs, individual and batch</p>
      </div>

      <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
        {loading || !summary ? Array.from({ length: 4 }).map((_, i) => <SkeletonCard key={i} />) : (
          <>
            <div className="card p-4">
              <History size={15} className="mb-2 text-primary-500" />
              <p className="font-display text-xl font-bold text-ink-900">{formatNumber(summary.totalRuns)}</p>
              <p className="mt-1 text-xs text-ink-500">Total Prediction Runs</p>
            </div>
            <div className="card p-4">
              <Users size={15} className="mb-2 text-secondary-500" />
              <p className="font-display text-xl font-bold text-ink-900">{formatNumber(summary.customersAnalyzed)}</p>
              <p className="mt-1 text-xs text-ink-500">Customers Analyzed</p>
            </div>
            <div className="card p-4">
              <ShieldAlert size={15} className="mb-2 text-danger-500" />
              <p className="font-display text-xl font-bold text-ink-900">{formatNumber(summary.highRiskFound)}</p>
              <p className="mt-1 text-xs text-ink-500">High Risk Found</p>
            </div>
            <div className="card p-4">
              <Clock size={15} className="mb-2 text-warning-500" />
              <p className="font-display text-xl font-bold text-ink-900">{timeAgo(summary.lastPrediction)}</p>
              <p className="mt-1 text-xs text-ink-500">Last Prediction</p>
            </div>
          </>
        )}
      </div>

      <div className="flex flex-wrap gap-3">
        <select value={typeFilter} onChange={(e) => setTypeFilter(e.target.value)} className="input-field w-fit">
          <option value="All">All Types</option>
          <option value="Individual">Individual</option>
          <option value="CSV Batch">CSV Batch</option>
        </select>
        <select value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)} className="input-field w-fit">
          <option value="All">All Statuses</option>
          <option value="Completed">Completed</option>
          <option value="Failed">Failed</option>
          <option value="Processing">Processing</option>
        </select>
      </div>

      <div className="card overflow-hidden">
        {loading ? (
          <div>{Array.from({ length: 5 }).map((_, i) => <SkeletonRow key={i} />)}</div>
        ) : filtered.length === 0 ? (
          <div className="p-6">
            <EmptyState
              icon={<History size={22} />}
              title="No Prediction History"
              description="Run your first prediction to see results here."
              action={<button onClick={() => navigate('/prediction/new')} className="btn-primary">New Prediction</button>}
            />
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="min-w-full text-left text-sm">
              <thead className="bg-surface-50 text-xs uppercase tracking-wide text-ink-400">
                <tr>
                  <th className="px-5 py-3 font-semibold">Date &amp; Time</th>
                  <th className="px-5 py-3 font-semibold">Type</th>
                  <th className="px-5 py-3 font-semibold">Records</th>
                  <th className="px-5 py-3 font-semibold">High Risk</th>
                  <th className="px-5 py-3 font-semibold">Medium Risk</th>
                  <th className="px-5 py-3 font-semibold">Low Risk</th>
                  <th className="px-5 py-3 font-semibold">Status</th>
                  <th className="px-5 py-3 font-semibold">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-surface-border">
                {filtered.map((r) => {
                  const Icon = STATUS_ICON[r.status];
                  return (
                    <tr key={r.id} className="hover:bg-surface-50">
                      <td className="whitespace-nowrap px-5 py-3.5 text-ink-700">{formatDateTime(r.date)}</td>
                      <td className="whitespace-nowrap px-5 py-3.5 text-ink-700">{r.type}{r.fileName ? ` · ${r.fileName}` : ''}</td>
                      <td className="whitespace-nowrap px-5 py-3.5 text-ink-700">{formatNumber(r.records)}</td>
                      <td className="whitespace-nowrap px-5 py-3.5 text-danger-600">{formatNumber(r.high)}</td>
                      <td className="whitespace-nowrap px-5 py-3.5 text-warning-600">{formatNumber(r.medium)}</td>
                      <td className="whitespace-nowrap px-5 py-3.5 text-success-600">{formatNumber(r.low)}</td>
                      <td className="whitespace-nowrap px-5 py-3.5">
                        <span className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-semibold ${STATUS_STYLE[r.status]}`}>
                          <Icon size={12} className={r.status === 'Processing' ? 'animate-spin' : ''} /> {r.status}
                        </span>
                      </td>
                      <td className="whitespace-nowrap px-5 py-3.5">
                        <button
                          onClick={() => navigate('/prediction/results', { state: { run: r } })}
                          className="text-xs font-semibold text-primary-600 hover:text-primary-700"
                        >
                          View Results
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
