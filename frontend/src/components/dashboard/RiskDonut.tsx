import { PieChart, Pie, Cell, ResponsiveContainer, Tooltip } from 'recharts';
import { useNavigate } from 'react-router-dom';
import { formatNumber } from '@/utils/format';

interface Slice { name: string; value: number; color: string; }

export default function RiskDonut({ data }: { data: Slice[] }) {
  const navigate = useNavigate();
  const total = data.reduce((s, d) => s + d.value, 0);

  function handleClick(name: string) {
    const risk = name.split(' ')[0];
    navigate(`/customers/search?risk=${risk}`);
  }

  return (
    <div className="relative">
      <ResponsiveContainer width="100%" height={220}>
        <PieChart>
          <Pie
            data={data}
            dataKey="value"
            nameKey="name"
            innerRadius={62}
            outerRadius={92}
            paddingAngle={3}
            cornerRadius={6}
            onClick={(d) => handleClick(d.name)}
            className="cursor-pointer outline-none"
          >
            {data.map((d) => (
              <Cell key={d.name} fill={d.color} stroke="none" />
            ))}
          </Pie>
          <Tooltip
            formatter={(value: number, name: string) => [`${formatNumber(value)} customers`, name]}
            contentStyle={{ borderRadius: 12, border: '1px solid #E6E8EF', fontSize: 13 }}
          />
        </PieChart>
      </ResponsiveContainer>
      <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center">
        <p className="font-display text-xl font-bold text-ink-900">{formatNumber(total)}</p>
        <p className="text-xs text-ink-400">Total</p>
      </div>
      <div className="mt-4 flex flex-wrap justify-center gap-4">
        {data.map((d) => (
          <button key={d.name} onClick={() => handleClick(d.name)} className="flex items-center gap-1.5 text-xs text-ink-600 hover:text-ink-900">
            <span className="h-2.5 w-2.5 rounded-full" style={{ background: d.color }} />
            {d.name}
          </button>
        ))}
      </div>
    </div>
  );
}
