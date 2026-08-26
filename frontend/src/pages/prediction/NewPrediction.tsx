import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { ArrowRight } from 'lucide-react';
import IndividualForm from '@/components/prediction/IndividualForm';
import RiskBadge from '@/components/common/RiskBadge';
import RiskFactorBars from '@/components/customers/RiskFactorBars';
import type { Customer } from '@/types';
import { formatPercent, formatUSD } from '@/utils/format';

export default function NewPrediction() {
  const [result, setResult] = useState<Customer | null>(null);
  const navigate = useNavigate();

  return (
    <div className="space-y-6">
      <div>
        <h2 className="font-display text-xl font-bold text-ink-900 sm:text-2xl">New Prediction</h2>
        <p className="mt-1 text-sm text-ink-500">Analyze one customer using the key churn-risk signals</p>
      </div>

      <div className="card p-5 sm:p-7">
        {!result && <IndividualForm onComplete={setResult} />}
        {result && (
          <div className="animate-fadeIn space-y-6">
            <div className="flex flex-col items-center gap-3 border-b border-surface-border pb-6 text-center">
              <p className="text-sm text-ink-500">{result.customerId}</p>
              <p className="font-display text-4xl font-bold text-ink-900">{formatPercent(result.churnProbability)}</p>
              <RiskBadge level={result.riskLevel} />
              <p className="text-sm font-medium text-ink-700">{result.willChurn ? 'Will Churn' : 'Will Stay'}</p>
            </div>
            <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
              <div>
                <h4 className="mb-3 text-xs font-bold uppercase tracking-wide text-ink-400">Main Churn Drivers</h4>
                <RiskFactorBars drivers={result.drivers} />
              </div>
              <div className="rounded-xl border border-primary-100 bg-primary-50/50 p-4">
                <h4 className="mb-2 text-xs font-bold uppercase tracking-wide text-primary-600">AI Recommended Action</h4>
                <p className="font-medium text-ink-900">{result.recommendedOffer}</p>
                <p className="mt-2 text-sm text-ink-500">Reason: {result.reasonCode}</p>
                <div className="mt-4 flex flex-wrap gap-2 text-xs text-ink-500">
                  <span className="rounded-full bg-white px-2.5 py-1">Contract: {result.contract}</span>
                  <span className="rounded-full bg-white px-2.5 py-1">Monthly: {formatUSD(result.monthlyCharges)}</span>
                  <span className="rounded-full bg-white px-2.5 py-1">Satisfaction: {result.satisfaction}/5</span>
                </div>
              </div>
            </div>
            <div className="flex flex-wrap justify-center gap-3 pt-2">
              <button onClick={() => navigate(`/customers/${result.customerId}`)} className="btn-primary px-6 py-2.5">View Customer Details <ArrowRight size={15} /></button>
              <button onClick={() => setResult(null)} className="btn-secondary px-6 py-2.5">Predict Another Customer</button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
