import { AreaChart, Area, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid } from 'recharts';

interface Point { month: string; predictions: number; churnRate: number; highRisk: number; }

function CustomTooltip({ active, payload, label }: any) {
  if (!active || !payload?.length) return null;
  const p = payload[0].payload as Point;
  return (
    <div className="rounded-xl border border-surface-border bg-white px-3.5 py-2.5 text-xs shadow-card">
      <p className="mb-1.5 font-semibold text-ink-900">{label}</p>
      <p className="text-ink-500">Predictions: <span className="font-semibold text-ink-900">{p.predictions.toLocaleString()}</span></p>
      <p className="text-ink-500">High Risk: <span className="font-semibold text-danger-600">{p.highRisk.toLocaleString()}</span></p>
    </div>
  );
}

export default function TrendChart({ data }: { data: Point[] }) {
  return (
    <ResponsiveContainer width="100%" height={210}>
      <AreaChart data={data} margin={{ top: 10, right: 8, left: -16, bottom: 0 }}>
        <defs>
          <linearGradient id="fillPredictions" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#7867E8" stopOpacity={0.3} />
            <stop offset="100%" stopColor="#7867E8" stopOpacity={0} />
          </linearGradient>
        </defs>
        <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#E6E8EF" />
        <XAxis dataKey="month" tick={{ fontSize: 12, fill: '#64748B' }} axisLine={false} tickLine={false} />
        <YAxis tick={{ fontSize: 12, fill: '#64748B' }} axisLine={false} tickLine={false} width={36} />
        <Tooltip content={<CustomTooltip />} />
        <Area type="monotone" dataKey="predictions" stroke="#7867E8" strokeWidth={2.5} fill="url(#fillPredictions)" animationDuration={700} />
      </AreaChart>
    </ResponsiveContainer>
  );
}
