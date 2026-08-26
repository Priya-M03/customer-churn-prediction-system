import { useEffect, useMemo, useState } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { Search, Download, ChevronLeft, ChevronRight, ArrowUpDown } from 'lucide-react';
import { searchCustomers } from '@/services/customerService';
import type { Customer } from '@/types';
import RiskBadge from '@/components/common/RiskBadge';
import { formatPercent, formatUSD } from '@/utils/format';
import { SkeletonRow } from '@/components/common/Skeleton';

const PAGE_SIZE = 10;

export default function PredictionResults() {
  const location = useLocation() as { state?: { run?: any } };
  const navigate = useNavigate();
  const [rows, setRows] = useState<Customer[]>([]);
  const [loading, setLoading] = useState(true);
  const [query, setQuery] = useState('');
  const [riskFilter, setRiskFilter] = useState('All');
  const [page, setPage] = useState(1);
  const [sortDesc, setSortDesc] = useState(true);

  useEffect(() => {
    (async () => {
      setLoading(true);
      const data = await searchCustomers({ sortBy: 'probability' });
      setRows(data);
      setLoading(false);
    })();
  }, []);

  const filtered = useMemo(() => {
    let r = rows;
    if (query.trim()) {
      const q = query.toLowerCase();
      r = r.filter((c) => c.customerId.toLowerCase().includes(q) || c.name.toLowerCase().includes(q));
    }
    if (riskFilter !== 'All') r = r.filter((c) => c.riskLevel === riskFilter);
    r = [...r].sort((a, b) => (sortDesc ? b.churnProbability - a.churnProbability : a.churnProbability - b.churnProbability));
    return r;
  }, [rows, query, riskFilter, sortDesc]);

  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const paged = filtered.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE);
  const run = location.state?.run;

  function exportCsv() {
    const header = ['Customer ID', 'Churn Probability', 'Risk Level', 'Prediction', 'Contract', 'Monthly Charges', 'Recommended Action'];
    const lines = filtered.map((c) => [c.customerId, formatPercent(c.churnProbability), c.riskLevel, c.willChurn ? 'Will Churn' : 'Will Stay', c.contract, c.monthlyCharges, c.recommendedAction]);
    const csv = [header, ...lines].map((r) => r.join(',')).join('\n');
    const blob = new Blob([csv], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'prediction_results.csv';
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="font-display text-xl font-bold text-ink-900 sm:text-2xl">Prediction Results</h2>
          <p className="mt-1 text-sm text-ink-500">
            {run ? `Batch: ${run.fileName ?? run.id} · ${run.records.toLocaleString()} records analyzed` : 'All predicted customers, most recent first'}
          </p>
        </div>
        <button onClick={exportCsv} className="btn-secondary"><Download size={15} /> Export</button>
      </div>

      <div className="card overflow-hidden">
        <div className="flex flex-col gap-3 border-b border-surface-border p-4 sm:flex-row sm:items-center">
          <div className="relative flex-1">
            <Search size={15} className="pointer-events-none absolute left-3.5 top-1/2 -translate-y-1/2 text-ink-300" />
            <input value={query} onChange={(e) => { setQuery(e.target.value); setPage(1); }} placeholder="Search customer ID or name…" className="input-field pl-9" />
          </div>
          <select value={riskFilter} onChange={(e) => { setRiskFilter(e.target.value); setPage(1); }} className="input-field w-fit">
            <option value="All">All Risk Levels</option>
            <option value="High">High</option>
            <option value="Medium">Medium</option>
            <option value="Low">Low</option>
          </select>
        </div>

        <div className="overflow-x-auto">
          <table className="min-w-full text-left text-sm">
            <thead className="bg-surface-50 text-xs uppercase tracking-wide text-ink-400">
              <tr>
                <th className="px-5 py-3 font-semibold">Customer ID</th>
                <th className="px-5 py-3 font-semibold">
                  <button onClick={() => setSortDesc((v) => !v)} className="flex items-center gap-1 hover:text-ink-700">Churn Probability <ArrowUpDown size={12} /></button>
                </th>
                <th className="px-5 py-3 font-semibold">Risk Level</th>
                <th className="px-5 py-3 font-semibold">Prediction</th>
                <th className="px-5 py-3 font-semibold">Contract</th>
                <th className="px-5 py-3 font-semibold">Monthly Charges</th>
                <th className="px-5 py-3 font-semibold">Recommended Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-surface-border">
              {loading ? (
                Array.from({ length: 6 }).map((_, i) => <tr key={i}><td colSpan={7}><SkeletonRow /></td></tr>)
              ) : paged.length === 0 ? (
                <tr><td colSpan={7} className="px-5 py-10 text-center text-ink-400">No results match your filters.</td></tr>
              ) : (
                paged.map((c) => (
                  <tr key={c.customerId} className="cursor-pointer hover:bg-surface-50" onClick={() => navigate(`/customers/${c.customerId}`)}>
                    <td className="whitespace-nowrap px-5 py-3.5 font-semibold text-ink-900">{c.customerId}</td>
                    <td className="whitespace-nowrap px-5 py-3.5 text-ink-700">{formatPercent(c.churnProbability)}</td>
                    <td className="whitespace-nowrap px-5 py-3.5"><RiskBadge level={c.riskLevel} size="sm" /></td>
                    <td className="whitespace-nowrap px-5 py-3.5 text-ink-700">{c.willChurn ? 'Will Churn' : 'Will Stay'}</td>
                    <td className="whitespace-nowrap px-5 py-3.5 text-ink-700">{c.contract}</td>
                    <td className="whitespace-nowrap px-5 py-3.5 text-ink-700">{formatUSD(c.monthlyCharges)}</td>
                    <td className="whitespace-nowrap px-5 py-3.5">
                      <button
                        onClick={(e) => { e.stopPropagation(); navigate('/retention'); }}
                        className="rounded-lg bg-primary-50 px-3 py-1.5 text-xs font-semibold text-primary-600 hover:bg-primary-100"
                      >
                        {c.recommendedAction}
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        <div className="flex items-center justify-between border-t border-surface-border px-5 py-3.5 text-sm">
          <p className="text-ink-500">Page {page} of {totalPages} · {filtered.length} results</p>
          <div className="flex gap-2">
            <button disabled={page <= 1} onClick={() => setPage((p) => p - 1)} className="btn-ghost disabled:opacity-30"><ChevronLeft size={16} /></button>
            <button disabled={page >= totalPages} onClick={() => setPage((p) => p + 1)} className="btn-ghost disabled:opacity-30"><ChevronRight size={16} /></button>
          </div>
        </div>
      </div>
    </div>
  );
}
