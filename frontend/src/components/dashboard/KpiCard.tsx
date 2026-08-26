import { ArrowUpRight, ArrowDownRight } from 'lucide-react';
import { useNavigate } from 'react-router-dom';
import clsx from 'clsx';
import { formatNumber } from '@/utils/format';
import { useCountUp } from '@/hooks/useCountUp';

interface KpiCardProps {
  label: string;
  value: number;
  change: number;
  icon: React.ReactNode;
  tone: 'primary' | 'danger' | 'warning' | 'success';
  to: string;
}

const TONE_BG: Record<KpiCardProps['tone'], string> = {
  primary: 'bg-primary-50 text-primary-600',
  danger: 'bg-danger-50 text-danger-600',
  warning: 'bg-warning-50 text-warning-600',
  success: 'bg-success-50 text-success-600',
};

export default function KpiCard({ label, value, change, icon, tone, to }: KpiCardProps) {
  const navigate = useNavigate();
  const animatedValue = useCountUp(value);
  const isUp = change >= 0;
  return (
    <button
      onClick={() => navigate(to)}
      className="card group w-full p-5 text-left transition-all hover:-translate-y-0.5 hover:shadow-card"
    >
      <div className="flex items-start justify-between">
        <div className={clsx('grid h-10 w-10 place-items-center rounded-xl transition-transform group-hover:scale-105', TONE_BG[tone])}>
          {icon}
        </div>
        <span
          className={clsx(
            'inline-flex items-center gap-0.5 rounded-full px-2 py-0.5 text-xs font-semibold',
            isUp ? 'bg-success-50 text-success-600' : 'bg-danger-50 text-danger-600'
          )}
        >
          {isUp ? <ArrowUpRight size={13} /> : <ArrowDownRight size={13} />}
          {Math.abs(change)}%
        </span>
      </div>
      <p className="mt-4 font-display text-2xl font-bold text-ink-900">{formatNumber(animatedValue)}</p>
      <p className="mt-1 text-sm text-ink-500">{label}</p>
      <p className="mt-2 text-xs font-medium text-ink-300 group-hover:text-primary-500">vs last month →</p>
    </button>
  );
}
