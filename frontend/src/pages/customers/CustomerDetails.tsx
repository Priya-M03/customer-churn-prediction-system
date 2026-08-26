import { useEffect, useState } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { ArrowLeft, Send, Gauge, ShieldAlert, Phone, CreditCard, CalendarDays, Activity } from 'lucide-react';
import { getCustomer } from '@/services/customerService';
import { sendRetentionOffer } from '@/services/retentionService';
import { useToast } from '@/hooks/useToast';
import type { Customer } from '@/types';
import RiskBadge from '@/components/common/RiskBadge';
import RiskFactorBars from '@/components/customers/RiskFactorBars';
import Modal from '@/components/common/Modal';
import EmptyState from '@/components/common/EmptyState';
import { formatINR, formatPercent, formatUSD } from '@/utils/format';

function MiniInfo({ icon, label, value }: { icon: React.ReactNode; label: string; value: string | number }) {
  return (
    <div className="customer-mini-card">
      <div className="customer-mini-icon">{icon}</div>
      <div className="min-w-0">
        <p className="customer-mini-label">{label}</p>
        <p className="customer-mini-value truncate">{value}</p>
      </div>
    </div>
  );
}

function CompactRow({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="flex items-center justify-between gap-4 border-b border-[#293531] py-2 text-xs last:border-0">
      <span className="text-[#7f8c85]">{label}</span>
      <span className="text-right font-semibold text-[#dfe6e1]">{value}</span>
    </div>
  );
}

export default function CustomerDetails() {
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const { showToast } = useToast();
  const [customer, setCustomer] = useState<Customer | null | undefined>(undefined);
  const [modalOpen, setModalOpen] = useState(false);
  const [sending, setSending] = useState(false);

  useEffect(() => {
    if (!id) return;
    (async () => setCustomer(await getCustomer(id)))();
  }, [id]);

  async function confirmSend() {
    if (!customer) return;
    setSending(true);
    await sendRetentionOffer(customer.customerId);
    setSending(false);
    setModalOpen(false);
    showToast(`Retention offer sent to ${customer.customerId}.`, 'success');
    setCustomer({ ...customer, offerStatus: 'Sent' });
  }

  if (customer === undefined) return <div className="py-20 text-center text-sm text-ink-400">Loading customer…</div>;
  if (customer === null) {
    return (
      <EmptyState
        icon={<Gauge size={22} />}
        title="Customer Not Found"
        description={`No customer matches "${id}". Try searching again.`}
        action={<button onClick={() => navigate('/customers/search')} className="btn-primary">Back to Search</button>}
      />
    );
  }

  const riskColor = customer.riskLevel === 'High' ? '#d47f8b' : customer.riskLevel === 'Medium' ? '#d2aa63' : '#70b89d';
  const circumference = 377;

  return (
    <div className="customer-details-page h-[calc(100vh-7.5rem)] min-h-[610px] overflow-hidden animate-fadeIn">
      {/* Compact header */}
      <div className="mb-3 flex items-center justify-between gap-3">
        <button onClick={() => navigate(-1)} className="btn-ghost -ml-2 px-2 py-1.5"><ArrowLeft size={15} /> Back</button>
        <span className="hidden rounded-full border border-[#30413b] bg-[#111917] px-3 py-1 text-[10px] font-bold uppercase tracking-[.14em] text-[#8b9891] sm:inline-flex">Customer intelligence</span>
      </div>

      {/* Everything important is intentionally kept inside this single viewport */}
      <div className="grid h-[calc(100%-2.75rem)] grid-cols-12 gap-4">
        {/* Left / main */}
        <section className="col-span-12 flex min-h-0 flex-col gap-4 xl:col-span-8">
          <div className="customer-detail-hero shrink-0 rounded-[22px] border border-[#34443e] p-4 sm:p-5">
            <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
              <div className="flex min-w-0 items-center gap-3">
                <div className="grid h-12 w-12 shrink-0 place-items-center rounded-2xl bg-[#2b2142] font-display text-lg font-bold text-[#c8b9ed]">{customer.name.charAt(0)}</div>
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    <h1 className="truncate font-display text-xl font-bold text-[#edf2ee]">{customer.name}</h1>
                    <RiskBadge level={customer.riskLevel} size="sm" />
                  </div>
                  <p className="mt-1 truncate text-xs text-[#7f8c85]">{customer.customerId} · {customer.email} · {customer.phone}</p>
                </div>
              </div>
              <div className="flex items-center gap-5 sm:border-l sm:border-[#34443e] sm:pl-5">
                <div><p className="font-display text-2xl font-bold" style={{ color: riskColor }}>{formatPercent(customer.churnProbability)}</p><p className="text-[10px] text-[#7f8c85]">Churn probability</p></div>
                <div><p className="font-display text-sm font-bold text-[#edf2ee]">{customer.willChurn ? 'Will Churn' : 'Will Stay'}</p><p className="text-[10px] text-[#7f8c85]">Prediction</p></div>
              </div>
            </div>
          </div>

          <div className="customer-risk-panel min-h-0 flex-1 overflow-hidden rounded-[22px] border border-[#34443e] p-4 sm:p-5">
            <div className="grid h-full min-h-0 gap-5 lg:grid-cols-[180px_minmax(0,1fr)]">
              <div className="flex flex-col items-center justify-center rounded-2xl border border-[#293531] bg-[#0d1412]/80 p-4">
                <div className="relative grid h-32 w-32 place-items-center">
                  <svg width="128" height="128" viewBox="0 0 144 144" className="-rotate-90">
                    <circle cx="72" cy="72" r="60" fill="none" stroke="#26322f" strokeWidth="10" />
                    <circle cx="72" cy="72" r="60" fill="none" stroke={riskColor} strokeWidth="10" strokeLinecap="round" strokeDasharray={circumference} strokeDashoffset={circumference * (1 - customer.churnProbability)} className="transition-all duration-1000 ease-out" />
                  </svg>
                  <div className="absolute text-center"><span className="font-display text-2xl font-bold text-[#edf2ee]">{formatPercent(customer.churnProbability)}</span><span className="block text-[9px] font-bold uppercase tracking-wider text-[#7f8c85]">risk</span></div>
                </div>
                <div className="mt-2 text-center"><p className="text-[10px] uppercase tracking-wider text-[#7f8c85]">Retention priority</p><p className="mt-1 font-display text-xl font-bold text-[#edf2ee]">{customer.retentionPriority}<span className="text-xs text-[#7f8c85]">/100</span></p></div>
              </div>

              <div className="min-h-0 overflow-hidden">
                <div className="flex items-center justify-between gap-3">
                  <div><h2 className="font-display text-sm font-bold text-[#edf2ee]">Churn Risk Analysis</h2><p className="mt-1 text-[11px] text-[#7f8c85]">Top signals influencing this customer's prediction.</p></div>
                  <span className="hidden rounded-full bg-[#18372f] px-2.5 py-1 text-[9px] font-bold uppercase tracking-wider text-[#8fd0b5] sm:inline-flex">Live signal</span>
                </div>
                <div className="mt-3"><RiskFactorBars drivers={customer.drivers.slice(0, 5)} /></div>
                <div className="mt-3 grid grid-cols-3 gap-2">
                  <MiniInfo icon={<CalendarDays size={14}/>} label="Tenure" value={`${customer.tenureMonths} months`} />
                  <MiniInfo icon={<CreditCard size={14}/>} label="Monthly" value={formatUSD(customer.monthlyCharges)} />
                  <MiniInfo icon={<Activity size={14}/>} label="Satisfaction" value={`${customer.satisfaction}/5`} />
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Right / only essential information */}
        <aside className="col-span-12 flex min-h-0 flex-col gap-4 xl:col-span-4">
          <div className="grid grid-cols-2 gap-3">
            <MiniInfo icon={<CalendarDays size={14}/>} label="Last prediction" value={new Date(customer.lastPredictionDate).toLocaleDateString()} />
            <MiniInfo icon={<CreditCard size={14}/>} label="Customer value" value={formatINR(customer.estimatedValue)} />
            <MiniInfo icon={<Phone size={14}/>} label="Service calls" value={customer.serviceCalls} />
            <MiniInfo icon={<Activity size={14}/>} label="Late payments" value={customer.latePayments} />
          </div>

          <div className="card min-h-0 flex-1 overflow-hidden p-4 sm:p-5">
            <div className="mb-3 flex items-center gap-2"><ShieldAlert size={16} className="text-[#d47f8b]"/><h3 className="font-display text-sm font-bold text-[#edf2ee]">Key customer profile</h3></div>
            <div className="grid grid-cols-2 gap-x-5">
              <CompactRow label="Age" value={customer.age} />
              <CompactRow label="Contract" value={customer.contract} />
              <CompactRow label="Internet" value={customer.internetService} />
              <CompactRow label="Tech Support" value={customer.techSupport} />
              <CompactRow label="Security" value={customer.onlineSecurity} />
              <CompactRow label="Payment" value={customer.paymentMethod} />
              <CompactRow label="Total charges" value={formatUSD(customer.totalCharges)} />
              <CompactRow label="Credit score" value={customer.creditScore} />
            </div>
          </div>

          <div className="rounded-[20px] border border-[#4a3d28] bg-gradient-to-br from-[#282117] to-[#151714] p-4">
            <div className="flex items-start gap-3">
              <div className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-[#3b311f] text-[#d2aa63]"><Send size={15}/></div>
              <div className="min-w-0 flex-1"><p className="text-[10px] font-bold uppercase tracking-wider text-[#a28d63]">Recommended action</p><p className="mt-1 text-sm font-semibold text-[#edf2ee]">{customer.recommendedOffer}</p><p className="mt-1 text-[10px] text-[#8d9189]">{customer.reasonCode}</p></div>
            </div>
            <button onClick={() => setModalOpen(true)} disabled={customer.offerStatus === 'Sent' || customer.offerStatus === 'Accepted'} className="btn-primary mt-3 w-full justify-center text-xs"><Send size={13}/>{customer.offerStatus === 'Sent' ? 'Offer Sent' : customer.offerStatus === 'Accepted' ? 'Offer Accepted' : 'Send Retention Offer'}</button>
          </div>
        </aside>
      </div>

      <Modal
        open={modalOpen}
        onClose={() => setModalOpen(false)}
        title="Send Retention Offer?"
        footer={<><button onClick={() => setModalOpen(false)} className="btn-secondary">Cancel</button><button onClick={confirmSend} disabled={sending} className="btn-primary">{sending ? 'Sending…' : 'Confirm & Send'}</button></>}
      >
        <div className="space-y-2 text-sm"><p className="text-ink-500">Customer</p><p className="font-semibold text-ink-900">{customer.customerId} · {customer.name}</p><p className="pt-2 text-ink-500">Offer</p><p className="font-semibold text-ink-900">{customer.recommendedOffer}</p></div>
      </Modal>
    </div>
  );
}
