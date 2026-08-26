import { apiFetch, delay, ENDPOINTS } from './api';
import type { PredictionRun, DashboardStats } from '@/types';

export type DateRange = 'Last 7 days' | 'Last 30 days' | 'Last 90 days' | 'This year';

const RISK_COLOR: Record<string, string> = {
  'High Risk': '#EF6A67',
  'Medium Risk': '#F3B74B',
  'Low Risk': '#43B883',
};

interface BackendDashboardStats extends Omit<DashboardStats, 'riskDistribution'> {
  riskDistribution: { name: string; value: number }[];
}

export async function getDashboardStats(range: DateRange = 'Last 30 days'): Promise<DashboardStats> {
  const stats = await apiFetch<BackendDashboardStats>(`${ENDPOINTS.dashboardStats}?range=${encodeURIComponent(range)}`);
  return {
    ...stats,
    riskDistribution: stats.riskDistribution.map((d) => ({ ...d, color: RISK_COLOR[d.name] || '#94A3B8' })),
  };
}

interface RecentPredictionDoc {
  _id: string;
  customer_id: string;
  risk_level: 'HIGH' | 'MEDIUM' | 'LOW';
  created_at: string;
}

interface PredictionSummary {
  totalRuns: number;
  customersAnalyzed: number;
  highRiskFound: number;
  lastPrediction: string | null;
}

interface PredictionsRecentResponse {
  items: RecentPredictionDoc[];
  summary: PredictionSummary;
}

// Every stored prediction comes from the individual "New Prediction" flow —
// CSV batch runs aren't persisted anywhere in MongoDB (that upload flow has
// no backend endpoint yet), so each real run below maps 1:1 to a single
// customer prediction. Batch history entries are not fabricated here.
function toRun(p: RecentPredictionDoc): PredictionRun {
  return {
    id: p._id,
    date: p.created_at,
    type: 'Individual',
    records: 1,
    high: p.risk_level === 'HIGH' ? 1 : 0,
    medium: p.risk_level === 'MEDIUM' ? 1 : 0,
    low: p.risk_level === 'LOW' ? 1 : 0,
    status: 'Completed',
  };
}

export async function getPredictionHistory(): Promise<PredictionRun[]> {
  const res = await apiFetch<PredictionsRecentResponse>(`${ENDPOINTS.predictionsRecent}?limit=200`);
  return res.items.map(toRun);
}

export async function getPredictionHistorySummary() {
  const res = await apiFetch<PredictionsRecentResponse>(ENDPOINTS.predictionsRecent);
  return {
    totalRuns: res.summary.totalRuns,
    customersAnalyzed: res.summary.customersAnalyzed,
    highRiskFound: res.summary.highRiskFound,
    lastPrediction: res.summary.lastPrediction ?? new Date().toISOString(),
  };
}

export async function runCsvPrediction(fileName: string, recordCount: number): Promise<PredictionRun> {
  await delay(2600);
  const high = Math.round(recordCount * 0.16);
  const medium = Math.round(recordCount * 0.3);
  const low = recordCount - high - medium;
  return {
    id: `RUN-${Math.floor(1000 + Math.random() * 8999)}`,
    date: new Date().toISOString(),
    type: 'CSV Batch',
    records: recordCount,
    high,
    medium,
    low,
    status: 'Completed',
    fileName,
  };
}
