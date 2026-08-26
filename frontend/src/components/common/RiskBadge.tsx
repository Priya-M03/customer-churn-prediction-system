import clsx from 'clsx';
import type { RiskLevel } from '@/types';

const STYLES: Record<RiskLevel, string> = {
  High: 'bg-danger-50 text-danger-600 ring-1 ring-inset ring-danger-100',
  Medium: 'bg-warning-50 text-warning-600 ring-1 ring-inset ring-warning-100',
  Low: 'bg-success-50 text-success-600 ring-1 ring-inset ring-success-100',
};

const DOT: Record<RiskLevel, string> = { High: 'bg-danger-500', Medium: 'bg-warning-500', Low: 'bg-success-500' };

export default function RiskBadge({ level, size = 'md' }: { level: RiskLevel; size?: 'sm' | 'md' }) {
  return (
    <span
      className={clsx(
        'inline-flex items-center gap-1.5 rounded-full font-semibold',
        STYLES[level],
        size === 'sm' ? 'px-2 py-0.5 text-[11px]' : 'px-2.5 py-1 text-xs'
      )}
    >
      <span className={clsx('h-1.5 w-1.5 rounded-full', DOT[level])} />
      {level} Risk
    </span>
  );
}
