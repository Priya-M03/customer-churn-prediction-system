import { useEffect, useState } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { Search, Users } from 'lucide-react';
import { searchCustomers, type TenureBucket } from '@/services/customerService';
import type { Customer, RiskLevel, Contract, PaymentMethod } from '@/types';
import RiskBadge from '@/components/common/RiskBadge';
import EmptyState from '@/components/common/EmptyState';
import { SkeletonRow } from '@/components/common/Skeleton';
import { formatDate, formatPercent, formatUSD } from '@/utils/format';

export default function SearchCustomer() {
  const [searchParams, setSearchParams] = useSearchParams();
  const navigate = useNavigate();
  const [query, setQuery] = useState(searchParams.get('q') || '');
  const [risk, setRisk] = useState<RiskLevel | 'All'>((searchParams.get('risk') as RiskLevel) || 'All');
  const [contract, setContract] = useState<Contract | 'All'>((searchParams.get('contract') as Contract) || 'All');
  const [paymentMethod, setPaymentMethod] = useState<PaymentMethod | 'All'>('All');
  const [tenure, setTenure] = useState<TenureBucket | 'All'>('All');
  const [churnStatus, setChurnStatus] = useState<'Will Churn' | 'Will Stay' | 'All'>((searchParams.get('churnStatus') as any) || 'All');
  const [results, setResults] = useState<Customer[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const minProb = searchParams.get('minProb');
    (async () => {
      setLoading(true);
      let r = await searchCustomers({ query, risk, contract, paymentMethod, tenure, churnStatus, sortBy: 'probability' });
      if (minProb) r = r.filter((c) => c.churnProbability * 100 >= Number(minProb));
      setResults(r);
      setLoading(false);
    })();
  }, [query, risk, contract, paymentMethod, tenure, churnStatus]);

  useEffect(() => {
    const params: Record<string, string> = {};
    if (query) params.q = query;
    if (risk !== 'All') params.risk = risk;
    if (contract !== 'All') params.contract = contract;
    if (churnStatus !== 'All') params.churnStatus = churnStatus;
    setSearchParams(params, { replace: true });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [query, risk, contract, churnStatus]);

  return (
    <div className="space-y-6">
      <div>
        <h2 className="font-display text-xl font-bold text-ink-900 sm:text-2xl">Search Customers</h2>
        <p className="mt-1 text-sm text-ink-500">Find customer profiles, predictions, and churn risk.</p>
      </div>

      <div className="card p-4">
        <div className="relative">
          <Search size={16} className="pointer-events-none absolute left-3.5 top-1/2 -translate-y-1/2 text-ink-300" />
          <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search by Customer ID, name, email or phone…" className="input-field pl-10" />
        </div>
        <div className="mt-3 flex flex-wrap gap-3">
          <select value={risk} onChange={(e) => setRisk(e.target.value as any)} className="input-field w-fit">
            <option value="All">Risk Level: All</option>
            <option value="High">High Risk</option>
            <option value="Medium">Medium Risk</option>
            <option value="Low">Low Risk</option>
          </select>
          <select value={contract} onChange={(e) => setContract(e.target.value as any)} className="input-field w-fit">
            <option value="All">Contract Type: All</option>
            <option value="Month-to-month">Month-to-month</option>
            <option value="One year">One year</option>
            <option value="Two year">Two year</option>
          </select>
          <select value={paymentMethod} onChange={(e) => setPaymentMethod(e.target.value as any)} className="input-field w-fit">
            <option value="All">Payment Method: All</option>
            <option value="Credit Card">Credit Card</option>
            <option value="UPI">UPI</option>
            <option value="Net Banking">Net Banking</option>
            <option value="Debit Card">Debit Card</option>
          </select>
          <select value={tenure} onChange={(e) => setTenure(e.target.value as any)} className="input-field w-fit">
            <option value="All">Tenure: All</option>
            <option value="0-6 months">0–6 months</option>
            <option value="7-12 months">7–12 months</option>
            <option value="13-24 months">13–24 months</option>
            <option value="25+ months">25+ months</option>
          </select>
          <select value={churnStatus} onChange={(e) => setChurnStatus(e.target.value as any)} className="input-field w-fit">
            <option value="All">Churn Status: All</option>
            <option value="Will Churn">Will Churn</option>
            <option value="Will Stay">Will Stay</option>
          </select>
        </div>
      </div>

      <div className="card overflow-hidden">
        {loading ? (
          <div>{Array.from({ length: 6 }).map((_, i) => <SkeletonRow key={i} />)}</div>
        ) : results.length === 0 ? (
          <div className="p-6">
            <EmptyState icon={<Users size={22} />} title="No Customers Found" description="Try changing your search or filters." />
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="min-w-full text-left text-sm">
              <thead className="bg-surface-50 text-xs uppercase tracking-wide text-ink-400">
                <tr>
                  <th className="px-5 py-3 font-semibold">Customer</th>
                  <th className="px-5 py-3 font-semibold">Contract</th>
                  <th className="px-5 py-3 font-semibold">Tenure</th>
                  <th className="px-5 py-3 font-semibold">Monthly Charges</th>
                  <th className="px-5 py-3 font-semibold">Churn Probability</th>
                  <th className="px-5 py-3 font-semibold">Risk</th>
                  <th className="px-5 py-3 font-semibold">Last Prediction</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-surface-border">
                {results.slice(0, 60).map((c) => (
                  <tr key={c.customerId} className="cursor-pointer hover:bg-surface-50" onClick={() => navigate(`/customers/${c.customerId}`)}>
                    <td className="whitespace-nowrap px-5 py-3.5">
                      <p className="font-semibold text-ink-900">{c.customerId} · {c.name}</p>
                      <p className="text-xs text-ink-400">{c.email} · {c.phone}</p>
                    </td>
                    <td className="whitespace-nowrap px-5 py-3.5 text-ink-700">{c.contract}</td>
                    <td className="whitespace-nowrap px-5 py-3.5 text-ink-700">{c.tenureMonths} months</td>
                    <td className="whitespace-nowrap px-5 py-3.5 text-ink-700">{formatUSD(c.monthlyCharges)}</td>
                    <td className="whitespace-nowrap px-5 py-3.5 font-medium text-ink-700">{formatPercent(c.churnProbability)}</td>
                    <td className="whitespace-nowrap px-5 py-3.5"><RiskBadge level={c.riskLevel} size="sm" /></td>
                    <td className="whitespace-nowrap px-5 py-3.5 text-ink-500">{formatDate(c.lastPredictionDate)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
