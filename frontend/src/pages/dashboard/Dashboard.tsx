import { useEffect, useState } from 'react';
import { Users, ShieldAlert, ShieldQuestion, ShieldCheck } from 'lucide-react';
import { getDashboardStats, type DateRange } from '@/services/predictionService';
import type { DashboardStats } from '@/types';
import KpiCard from '@/components/dashboard/KpiCard';
import RiskDonut from '@/components/dashboard/RiskDonut';
import TrendChart from '@/components/dashboard/TrendChart';
import DashboardCsvCard from '@/components/dashboard/DashboardCsvCard';
import { SkeletonCard } from '@/components/common/Skeleton';
import { useAuth } from '@/hooks/useAuth';

const RANGES: DateRange[] = ['Last 7 days', 'Last 30 days', 'Last 90 days', 'This year'];

export default function Dashboard() {
  const { user } = useAuth();
  const [stats, setStats] = useState<DashboardStats | null>(null);
  const [loading, setLoading] = useState(true);
  const [dateRange, setDateRange] = useState<DateRange>('Last 30 days');

  useEffect(() => {
    let cancelled = false;
    (async () => {
      setLoading(true);
      const s = await getDashboardStats(dateRange);
      if (!cancelled) {
        setStats(s);
        setLoading(false);
      }
    })();
    return () => { cancelled = true; };
  }, [dateRange]);

  const greeting = new Date().getHours() < 12 ? 'Good morning' : new Date().getHours() < 18 ? 'Good afternoon' : 'Good evening';

  return (
    <div className="flex flex-col gap-5 lg:h-[calc(100vh-8rem)] lg:justify-between">
      {/* Page header */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <p className="text-sm text-ink-500">{greeting}, {user?.fullName?.split(' ')[0]} 👋</p>
          <h2 className="font-display text-xl font-bold text-ink-900 sm:text-2xl">Here's what's happening with your customers</h2>
        </div>
        <select
          value={dateRange}
          onChange={(e) => setDateRange(e.target.value as DateRange)}
          className="input-field w-fit"
        >
          {RANGES.map((r) => <option key={r}>{r}</option>)}
        </select>
      </div>

      {/* KPI cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4 animate-fadeIn" key={dateRange}>
        {loading || !stats ? (
          Array.from({ length: 4 }).map((_, i) => <SkeletonCard key={i} />)
        ) : (
          <>
            <KpiCard label="Total Predictions" value={stats.totalPredictions} change={stats.totalPredictionsChange} icon={<Users size={18} />} tone="primary" to="/prediction/history" />
            <KpiCard label="High Risk Customers" value={stats.highRisk} change={stats.highRiskChange} icon={<ShieldAlert size={18} />} tone="danger" to="/customers/search?risk=High" />
            <KpiCard label="Medium Risk Customers" value={stats.mediumRisk} change={stats.mediumRiskChange} icon={<ShieldQuestion size={18} />} tone="warning" to="/customers/search?risk=Medium" />
            <KpiCard label="Low Risk Customers" value={stats.lowRisk} change={stats.lowRiskChange} icon={<ShieldCheck size={18} />} tone="success" to="/customers/search?risk=Low" />
          </>
        )}
      </div>

      {/* Bottom row: CSV upload + Risk distribution + Prediction trend */}
      <div className="grid flex-1 grid-cols-1 gap-5 lg:grid-cols-[0.9fr_1fr_1.3fr]">
        <DashboardCsvCard />

        <div className="card p-5">
          <h3 className="font-display text-sm font-semibold text-ink-900">Risk Distribution</h3>
          <p className="mb-1 text-xs text-ink-400">Current customer risk classification</p>
          {stats && <RiskDonut data={stats.riskDistribution} />}
        </div>

        <div className="card p-5">
          <h3 className="font-display text-sm font-semibold text-ink-900">Prediction Trend</h3>
          <p className="mb-1 text-xs text-ink-400">Monthly prediction volume</p>
          {stats && <TrendChart data={stats.trend} />}
        </div>
      </div>
    </div>
  );
}
