interface Driver { label: string; weight: number; }

export default function RiskFactorBars({ drivers }: { drivers: Driver[] }) {
  return (
    <div className="space-y-3.5">
      {drivers.map((d) => (
        <div key={d.label}>
          <div className="mb-1 flex items-center justify-between text-sm">
            <span className="text-ink-700">{d.label}</span>
            <span className="font-semibold text-ink-500">{d.weight}%</span>
          </div>
          <div className="h-2 w-full overflow-hidden rounded-full bg-surface-100">
            <div
              className="h-full rounded-full bg-gradient-to-r from-primary-400 to-primary-600 transition-all duration-700"
              style={{ width: `${d.weight}%` }}
            />
          </div>
        </div>
      ))}
    </div>
  );
}
