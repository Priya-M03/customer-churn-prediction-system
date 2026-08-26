import { Sparkles, ArrowRight } from 'lucide-react';
import { useNavigate } from 'react-router-dom';

const INSIGHTS = [
  'High-risk customers are primarily concentrated among month-to-month contracts.',
  'Customers with low satisfaction and frequent service calls show elevated churn probability.',
  'High monthly charges are strongly associated with churn risk.',
];

export default function AiInsights() {
  const navigate = useNavigate();
  return (
    <div className="card p-5">
      <div className="mb-3 flex items-center gap-2">
        <div className="grid h-8 w-8 place-items-center rounded-lg bg-primary-50 text-primary-600">
          <Sparkles size={16} />
        </div>
        <h3 className="font-display text-sm font-semibold text-ink-900">AI Insights</h3>
      </div>
      <ul className="space-y-3">
        {INSIGHTS.map((text, i) => (
          <li key={i} className="flex gap-2.5 text-sm text-ink-700">
            <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-primary-400" />
            {text}
          </li>
        ))}
      </ul>
      <button
        onClick={() => navigate('/scenario')}
        className="mt-4 inline-flex items-center gap-1.5 text-sm font-semibold text-primary-600 hover:text-primary-700"
      >
        View Detailed Analysis <ArrowRight size={14} />
      </button>
    </div>
  );
}
