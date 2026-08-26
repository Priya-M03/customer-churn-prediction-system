import { useEffect, useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Activity, ArrowUpRight, BadgeIndianRupee, CheckCircle2, Eye, Gift,
  Mail, MessageCircle, PhoneCall, Send, ShieldAlert, Target, TrendingUp, Zap,
  X, RadioTower
} from 'lucide-react';
import { getRetentionStats, getAtRiskCustomers, sendRetentionOffer } from '@/services/retentionService';
import type { Customer, RetentionStats } from '@/types';
import RiskBadge from '@/components/common/RiskBadge';
import Modal from '@/components/common/Modal';
import EmptyState from '@/components/common/EmptyState';
import { SkeletonRow } from '@/components/common/Skeleton';
import { useToast } from '@/hooks/useToast';
import { formatINR, formatPercent } from '@/utils/format';



export default function Retention() {
  const navigate = useNavigate();
  const { showToast } = useToast();
  const [stats, setStats] = useState<RetentionStats | null>(null);
  const [customers, setCustomers] = useState<Customer[]>([]);
  const [loading, setLoading] = useState(true);
  const [modalCustomer, setModalCustomer] = useState<Customer | null>(null);
  const [drawerCustomer, setDrawerCustomer] = useState<Customer | null>(null);
  const [sending, setSending] = useState(false);
  const [channel, setChannel] = useState('Email');
  const [filter, setFilter] = useState<'All' | 'Critical' | 'Offer Ready' | 'Contacted'>('All');
  const [search, setSearch] = useState('');
  const [liveTime, setLiveTime] = useState(new Date());

  useEffect(() => {
    let mounted = true;
    (async () => {
      setLoading(true);
      const [s, c] = await Promise.all([getRetentionStats(), getAtRiskCustomers()]);
      if (mounted) { setStats(s); setCustomers(c); setLoading(false); }
    })();
    const timer = window.setInterval(() => setLiveTime(new Date()), 1000);
    return () => { mounted = false; window.clearInterval(timer); };
  }, []);

  async function confirmSend() {
    if (!modalCustomer) return;
    setSending(true);
    await sendRetentionOffer(modalCustomer.customerId);
    setSending(false);
    const id = modalCustomer.customerId;
    setCustomers(prev => prev.map(c => c.customerId === id ? { ...c, offerStatus: 'Sent' } : c));
    setModalCustomer(null);
    showToast(`Offer sent via ${channel} to ${id}.`, 'success');
  }

  const priority = useMemo(() => customers
    .filter(c => {
      const q = search.trim().toLowerCase();
      const matchesSearch = !q || c.name.toLowerCase().includes(q) || c.customerId.toLowerCase().includes(q);
      if (!matchesSearch) return false;
      if (filter === 'Critical') return c.churnProbability >= 0.9;
      if (filter === 'Offer Ready') return c.offerStatus !== 'Sent' && c.offerStatus !== 'Accepted';
      if (filter === 'Contacted') return c.offerStatus === 'Sent' || c.offerStatus === 'Accepted';
      return true;
    })
    .sort((a, b) => b.retentionPriority - a.retentionPriority)
    .slice(0, 8), [customers, filter, search]);

  const atRisk = stats?.atRisk ?? 103;

  return (
    <div className="space-y-5 pb-8 animate-fadeIn">
      {/* Premium command center hero */}
      <section className="retention-hero relative overflow-hidden rounded-[24px] border border-[#303d39] p-5 sm:p-6">
        <div className="pointer-events-none absolute -right-24 -top-32 h-72 w-72 rounded-full bg-[#9b82d8]/15 blur-3xl" />
        <div className="pointer-events-none absolute -bottom-28 left-1/3 h-64 w-64 rounded-full bg-[#70b89d]/10 blur-3xl" />
        <div className="relative flex flex-col gap-5 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <div className="mb-2 flex items-center gap-2 text-[10px] font-bold uppercase tracking-[.18em] text-[#9caaa3]">
              <span className="live-dot" /> Live retention intelligence
            </div>
            <h2 className="font-display text-2xl font-bold tracking-tight text-[#f0f4f1] sm:text-3xl">Retention Intelligence Center</h2>
            <p className="mt-1.5 max-w-2xl text-sm text-[#99a7a0]">Prioritize high-risk customers, launch personalized offers and turn churn predictions into measurable retention outcomes.</p>
          </div>
          <div className="flex items-center gap-3 rounded-2xl border border-[#34443e] bg-[#0c1210]/70 px-4 py-3 backdrop-blur-xl">
            <div className="grid h-10 w-10 place-items-center rounded-xl bg-[#1b3a31] text-[#8fd0b5]"><RadioTower size={18}/></div>
            <div><p className="text-[10px] font-bold uppercase tracking-wider text-[#728078]">Model monitor</p><p className="mt-0.5 flex items-center gap-1.5 text-sm font-semibold text-[#dbe5df]"><span className="live-dot"/> AI model online</p></div>
            <div className="ml-2 hidden border-l border-[#34443e] pl-4 text-right sm:block"><p className="font-mono text-xs text-[#9caaa3]">{liveTime.toLocaleTimeString([], {hour:'2-digit', minute:'2-digit', second:'2-digit'})}</p><p className="text-[9px] uppercase tracking-wider text-[#66736d]">live</p></div>
          </div>
        </div>
      </section>

      {/* KPI strip */}
      <section className="grid grid-cols-2 gap-3 xl:grid-cols-4">
        <MetricCard icon={<ShieldAlert size={18}/>} label="High-Risk Customers" value={String(atRisk)} meta="Immediate attention" tone="danger" trend="8.2%" />
        <MetricCard icon={<BadgeIndianRupee size={18}/>} label="Revenue at Risk" value={formatINR(482000)} meta="Estimated monthly" tone="gold" trend="12.4%" />
        <MetricCard icon={<Target size={18}/>} label="Retention Opportunities" value="67" meta="Eligible for offers" tone="purple" trend="+14" />
        <MetricCard icon={<TrendingUp size={18}/>} label="Potential Saved" value={formatINR(stats?.revenueSaved ?? 18450)} meta="Estimated recovery" tone="teal" trend="+18.6%" />
      </section>

      {/* Live priority workspace */}
      <section className="grid gap-5 xl:grid-cols-[minmax(0,1.65fr)_minmax(310px,.8fr)]">
        <div className="card overflow-hidden">
          <div className="border-b border-[#293531] p-5">
            <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
              <div><div className="flex items-center gap-2"><Zap size={17} className="text-[#b09ae6]"/><h3 className="font-display text-base font-bold text-[#edf2ee]">Priority Customers</h3></div><p className="mt-1 text-xs text-[#78837e]">Highest churn probability and customer value, ranked by retention priority.</p></div>
              <div className="flex items-center gap-2"><div className="relative"><Activity size={14} className="absolute left-3 top-1/2 -translate-y-1/2 text-[#68736d]"/><input value={search} onChange={e=>setSearch(e.target.value)} placeholder="Search customer..." className="input-field w-[190px] pl-9" /></div></div>
            </div>
            <div className="mt-4 flex flex-wrap gap-2">
              {(['All','Critical','Offer Ready','Contacted'] as const).map(f=><button key={f} onClick={()=>setFilter(f)} className={`filter-chip ${filter===f?'active':''}`}>{f}{f==='Critical' && <span>{customers.filter(c=>c.churnProbability>=.9).length}</span>}</button>)}
            </div>
          </div>
          {loading ? <div>{Array.from({length:5}).map((_,i)=><SkeletonRow key={i}/>)}</div> : priority.length===0 ? <div className="p-8"><EmptyState icon={<ShieldAlert size={22}/>} title="No matching customers" description="Try another filter or search term."/></div> : <div className="divide-y divide-[#293531]">
            {priority.map((c, i) => <div key={c.customerId} className="customer-row group px-5 py-4" style={{animationDelay:`${i*55}ms`}}>
              <div className="grid gap-3 lg:grid-cols-[minmax(180px,1fr)_210px_auto] lg:items-center">
                <button onClick={()=>setDrawerCustomer(c)} className="flex min-w-0 items-center gap-3 text-left"><div className="customer-avatar">{c.name.charAt(0)}</div><div className="min-w-0"><p className="truncate text-sm font-semibold text-[#e7ebe6]">{c.name}</p><p className="truncate text-xs text-[#78837e]">{c.customerId} · {c.contract} · {c.tenureMonths} months</p></div></button>
                <div><div className="mb-1.5 flex items-center justify-between text-[10px] font-bold"><span className="text-[#78837e]">Churn risk</span><span className="text-[#d47f8b]">{formatPercent(c.churnProbability)}</span></div><div className="risk-meter"><div style={{width:`${c.churnProbability*100}%`}} /></div><div className="mt-1.5"><RiskBadge level={c.riskLevel} size="sm"/></div></div>
                <div className="flex items-center justify-end gap-2"><button onClick={()=>setModalCustomer(c)} disabled={c.offerStatus==='Sent'||c.offerStatus==='Accepted'} className="btn-primary px-3 py-2 text-xs"><Send size={12}/>{c.offerStatus==='Sent'?'Sent':c.offerStatus==='Accepted'?'Accepted':'Send Offer'}</button><button onClick={()=>showToast(`Call scheduled for ${c.customerId}.`,'success')} className="btn-secondary px-2.5"><PhoneCall size={14}/></button><button onClick={()=>navigate(`/customers/${c.customerId}`)} className="btn-ghost px-2"><Eye size={14}/></button></div>
              </div>
            </div>)}
          </div>}
          <div className="border-t border-[#293531] px-5 py-3"><button onClick={()=>navigate('/customers/search?risk=High')} className="flex items-center gap-1 text-xs font-semibold text-[#b09ae6] hover:text-[#c6b7ef]">View all high-risk customers <ArrowUpRight size={13}/></button></div>
        </div>

        <div className="space-y-5">
          <div className="card p-5">
            <div className="flex items-center justify-between"><div><p className="text-[10px] font-bold uppercase tracking-[.16em] text-[#78837e]">Retention performance</p><h3 className="mt-1 font-display text-lg font-bold text-[#edf2ee]">Customer outcomes</h3></div><div className="grid h-9 w-9 place-items-center rounded-xl bg-[#19342c] text-[#8fd0b5]"><TrendingUp size={17}/></div></div>
            <div className="mt-5 grid grid-cols-2 gap-3">
              <MiniStat label="Offers sent" value={String(stats?.offersSent ?? 56)}/>
              <MiniStat label="Customers saved" value={String(stats?.churnPrevented ?? 17)}/>
              <MiniStat label="Accepted" value={String(stats?.offersAccepted ?? 28)}/>
              <MiniStat label="Revenue saved" value={formatINR(stats?.revenueSaved ?? 18450)}/>
            </div>
          </div>
          <div className="card p-5">
            <div className="flex items-center gap-2"><CheckCircle2 size={17} className="text-[#70b89d]"/><h3 className="font-display text-sm font-bold text-[#edf2ee]">Next best action</h3></div>
            <p className="mt-2 text-xs leading-5 text-[#8b9891]">Start with customers above 90% churn probability and prioritize those with high customer value.</p>
            <button onClick={()=>setFilter('Critical')} className="mt-4 btn-secondary w-full justify-center text-xs">Show critical customers <ArrowUpRight size={13}/></button>
          </div>
        </div>
      </section>

      <Modal open={!!modalCustomer} onClose={()=>setModalCustomer(null)} title="Send Retention Offer?" footer={<><button onClick={()=>setModalCustomer(null)} className="btn-secondary">Cancel</button><button onClick={confirmSend} disabled={sending} className="btn-primary">{sending?'Sending…':'Confirm & Send'}</button></>}>{modalCustomer&&<div className="space-y-5"><div className="premium-modal-summary"><p className="text-xs text-[#78837e]">Customer</p><p className="mt-1 font-semibold text-[#e7ebe6]">{modalCustomer.name} · {modalCustomer.customerId}</p><p className="mt-1 text-xs text-[#d47f8b]">{formatPercent(modalCustomer.churnProbability)} high-risk probability</p></div><div><p className="label-text">Recommended offer</p><div className="rounded-xl border border-[#4a3d63] bg-[#29223d] p-3 text-sm font-semibold text-[#c8b9ed]">{modalCustomer.recommendedOffer}</div></div><div><p className="label-text">Delivery channel</p><div className="grid grid-cols-3 gap-2">{[['Email',<Mail size={15}/>],['SMS',<MessageCircle size={15}/>],['WhatsApp',<MessageCircle size={15}/>]].map(([name,icon])=><button key={name as string} onClick={()=>setChannel(name as string)} className={`flex items-center justify-center gap-1.5 rounded-xl border px-2 py-2.5 text-xs font-semibold ${channel===name?'border-[#8068be] bg-[#29223d] text-[#c8b9ed]':'border-[#293531] bg-[#111817] text-[#9da8a2]'}`}>{icon}{name}</button>)}</div></div></div>}</Modal>

      {drawerCustomer&&<div className="fixed inset-0 z-50"><div className="absolute inset-0 bg-black/65 backdrop-blur-sm" onClick={()=>setDrawerCustomer(null)}/><aside className="drawer-premium absolute right-0 top-0 h-full w-full max-w-md overflow-y-auto p-6 shadow-2xl"><div className="flex items-start justify-between"><div><span className="inline-flex rounded-full bg-[#38252a] px-2.5 py-1 text-[10px] font-bold text-[#d47f8b]">PRIORITY CUSTOMER</span><h3 className="mt-3 font-display text-xl font-bold text-[#edf2ee]">{drawerCustomer.name}</h3><p className="text-xs text-[#78837e]">{drawerCustomer.customerId}</p></div><button onClick={()=>setDrawerCustomer(null)} className="grid h-9 w-9 place-items-center rounded-xl border border-[#293531] bg-[#111817] text-[#9da8a2] hover:text-white"><X size={15}/></button></div><div className="mt-6 rounded-2xl border border-[#4b3e64] bg-gradient-to-br from-[#2a2240] via-[#1b1828] to-[#111817] p-5"><div className="flex items-center justify-between"><div><p className="text-xs text-[#8c83a4]">Churn probability</p><p className="mt-1 font-display text-4xl font-bold text-[#f0eafc]">{formatPercent(drawerCustomer.churnProbability)}</p></div><div className="grid h-12 w-12 place-items-center rounded-2xl bg-[#38252a] text-[#d47f8b]"><ShieldAlert size={20}/></div></div><div className="mt-4 risk-meter"><div style={{width:`${drawerCustomer.churnProbability*100}%`}}/></div></div><div className="mt-5 grid grid-cols-2 gap-3"><MiniStat label="Customer value" value={formatINR(drawerCustomer.estimatedValue)}/><MiniStat label="Monthly charges" value={formatINR(drawerCustomer.monthlyCharges)}/><MiniStat label="Tenure" value={`${drawerCustomer.tenureMonths} months`}/><MiniStat label="Contract" value={drawerCustomer.contract}/></div><div className="mt-6"><h4 className="font-display text-sm font-bold text-[#edf2ee]">Main risk factors</h4><div className="mt-3 space-y-2">{drawerCustomer.drivers.slice(0,4).map(d=><div key={d.label} className="rounded-xl border border-[#293531] bg-[#111817] p-3"><div className="flex justify-between text-xs"><span className="font-medium text-[#cbd3cd]">{d.label}</span><span className="font-bold text-[#d47f8b]">{Math.round(d.weight*100)}%</span></div><div className="mt-2 risk-meter"><div style={{width:`${d.weight*100}%`}}/></div></div>)}</div></div><div className="mt-6 rounded-2xl border border-[#4a3d28] bg-[#2a2418] p-4"><div className="flex gap-3"><Gift className="text-[#d2aa63]" size={18}/><div><p className="text-sm font-bold text-[#e7ebe6]">Recommended Action</p><p className="mt-1 text-xs leading-5 text-[#9da8a2]">{drawerCustomer.recommendedOffer}. Schedule a proactive support call to reduce unresolved service friction.</p></div></div></div><div className="mt-5 flex gap-2"><button onClick={()=>{setModalCustomer(drawerCustomer);setDrawerCustomer(null)}} className="btn-primary flex-1"><Send size={14}/> Send Offer</button><button onClick={()=>showToast(`Call scheduled for ${drawerCustomer.customerId}.`,'success')} className="btn-secondary"><PhoneCall size={15}/></button></div></aside></div>}
    </div>
  );
}

function MetricCard({icon,label,value,meta,tone,trend}:{icon:React.ReactNode;label:string;value:string;meta:string;tone:string;trend:string}){return <div className="metric-card group"><div className={`metric-icon ${tone}`}>{icon}</div><div className="min-w-0 flex-1"><p className="text-[10px] font-bold uppercase tracking-[.12em] text-[#78837e]">{label}</p><p className="mt-1 font-display text-xl font-bold tracking-tight text-[#edf2ee]">{value}</p><p className="mt-0.5 text-[10px] text-[#66736d]">{meta}</p></div><span className="metric-trend">↗ {trend}</span></div>}
function MiniStat({label,value}:{label:string;value:string}){return <div className="rounded-xl border border-[#293531] bg-[#0d1412] p-3"><p className="text-[9px] font-bold uppercase tracking-wider text-[#66736d]">{label}</p><p className="mt-1 font-display text-sm font-bold text-[#e7ebe6]">{value}</p></div>}
