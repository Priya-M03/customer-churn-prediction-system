import { useEffect, useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Menu, Search, Bell, ChevronDown, LogOut, UserCircle, Command, RadioTower } from 'lucide-react';
import { useAuth } from '@/hooks/useAuth';
import { MOCK_CUSTOMERS } from '@/data/mockCustomers';
import RiskBadge from '@/components/common/RiskBadge';
import { formatPercent } from '@/utils/format';

const NOTIFICATIONS = [
  { id: 1, title: 'New prediction completed', body: 'CSV batch of 12,500 records finished processing.', time: '12m ago', read: false },
  { id: 2, title: '320 customers identified as high risk', body: 'Review the retention center for recommended actions.', time: '1h ago', read: false },
  { id: 3, title: 'CSV upload completed', body: 'q3_customers.csv validated with 0 errors.', time: '3h ago', read: true },
  { id: 4, title: 'Retention action sent successfully', body: 'Discount offer sent to CUST10042.', time: 'Yesterday', read: true },
];

const SUGGESTED = ['High Risk Customers', 'Month-to-month Customers', 'Customers with >70% Churn Probability'];

export default function Header({ onOpenMobileMenu, title }: { onOpenMobileMenu: () => void; title: string }) {
  const { user } = useAuth();
  const navigate = useNavigate();
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [notifOpen, setNotifOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const [query, setQuery] = useState('');
  const [recent, setRecent] = useState<string[]>(['CUST10012', 'CUST10047', 'High Risk Customers']);
  const unread = NOTIFICATIONS.filter((n) => !n.read).length;

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen(true);
      }
      if (e.key === 'Escape') setPaletteOpen(false);
    }
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const results = useMemo(() => {
    if (!query.trim()) return [];
    const q = query.toLowerCase();
    return MOCK_CUSTOMERS.filter((c) => c.customerId.toLowerCase().includes(q) || c.name.toLowerCase().includes(q)).slice(0, 6);
  }, [query]);

  function goToCustomer(id: string) {
    setRecent((r) => [id, ...r.filter((x) => x !== id)].slice(0, 5));
    setPaletteOpen(false);
    setQuery('');
    navigate(`/customers/${id}`);
  }

  function runSuggested(term: string) {
    setPaletteOpen(false);
    setQuery('');
    if (term === 'High Risk Customers') navigate('/customers/search?risk=High');
    else if (term === 'Month-to-month Customers') navigate('/customers/search?contract=Month-to-month');
    else navigate('/customers/search?minProb=70');
  }

  return (
    <>
      <header className="sticky top-0 z-30 flex h-[72px] items-center gap-3 border-b border-[#26322f] bg-[#0a0f0e]/92 px-4 shadow-[0_12px_35px_-28px_rgba(0,0,0,.95)] backdrop-blur-2xl sm:px-6">
        <button onClick={onOpenMobileMenu} className="rounded-lg p-2 text-ink-500 hover:bg-surface-100 lg:hidden">
          <Menu size={20} />
        </button>

        <div className="flex items-center gap-2"><h1 className="font-display text-base font-semibold tracking-tight text-[#eef3ef] sm:text-lg">{title}</h1><span className="hidden items-center gap-1.5 rounded-full bg-[#18372f] px-2 py-1 text-[10px] font-bold text-[#8fd0b5] ring-1 ring-[#285546] sm:inline-flex"><RadioTower size={11}/> AI Online</span></div>

        <button
          onClick={() => setPaletteOpen(true)}
          className="ml-2 hidden max-w-xs flex-1 items-center gap-2 rounded-xl border border-surface-border bg-[#0d1412] px-3 py-2 text-sm text-[#899690] transition-colors hover:border-[#56665f] hover:bg-[#111a17] md:flex"
        >
          <Search size={15} />
          <span className="flex-1 text-left">Search customers, predictions…</span>
          <kbd className="flex items-center gap-0.5 rounded-md border border-surface-border bg-[#141d1a] px-1.5 py-0.5 text-[10px] font-semibold text-[#87948e]">
            <Command size={10} />K
          </kbd>
        </button>

        <div className="ml-auto flex items-center gap-1.5 sm:gap-2">
          <button onClick={() => setPaletteOpen(true)} className="rounded-lg p-2 text-ink-500 hover:bg-[#141d1a] md:hidden">
            <Search size={19} />
          </button>

          <div className="relative">
            <button
              onClick={() => { setNotifOpen((v) => !v); setProfileOpen(false); }}
              className="relative rounded-lg p-2 text-ink-500 hover:bg-surface-100"
            >
              <Bell size={19} />
              {unread > 0 && (
                <span className="absolute right-1.5 top-1.5 flex h-2 w-2">
                  <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-danger-500 opacity-75" />
                  <span className="relative inline-flex h-2 w-2 rounded-full bg-danger-500" />
                </span>
              )}
            </button>
            {notifOpen && (
              <div className="absolute right-0 z-40 mt-2 w-80 animate-fadeIn card overflow-hidden shadow-card">
                <div className="flex items-center justify-between border-b border-surface-border px-4 py-3">
                  <p className="font-display text-sm font-semibold text-ink-900">Notifications</p>
                  <span className="rounded-full bg-primary-50 px-2 py-0.5 text-[11px] font-semibold text-primary-600">{unread} new</span>
                </div>
                <div className="max-h-80 overflow-y-auto">
                  {NOTIFICATIONS.map((n) => (
                    <div key={n.id} className="flex gap-3 border-b border-surface-border px-4 py-3 last:border-0 hover:bg-surface-50">
                      <span className={`mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full ${n.read ? 'bg-transparent' : 'bg-primary-500'}`} />
                      <div className="min-w-0">
                        <p className="text-sm font-medium text-ink-900">{n.title}</p>
                        <p className="mt-0.5 line-clamp-2 text-xs text-ink-500">{n.body}</p>
                        <p className="mt-1 text-[11px] text-ink-300">{n.time}</p>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          <div className="relative">
            <button
              onClick={() => { setProfileOpen((v) => !v); setNotifOpen(false); }}
              className="flex items-center gap-2 rounded-xl px-1.5 py-1.5 hover:bg-surface-100 sm:px-2"
            >
              <div className="grid h-8 w-8 shrink-0 place-items-center rounded-full bg-primary-100 text-sm font-bold text-primary-700">
                {user?.fullName?.charAt(0) ?? 'U'}
              </div>
              <span className="hidden text-sm font-medium text-ink-700 sm:block">{user?.fullName?.split(' ')[0]}</span>
              <ChevronDown size={14} className="hidden text-ink-400 sm:block" />
            </button>
            {profileOpen && (
              <div className="absolute right-0 z-40 mt-2 w-56 animate-fadeIn card overflow-hidden shadow-card">
                <div className="border-b border-surface-border px-4 py-3">
                  <p className="truncate text-sm font-semibold text-ink-900">{user?.fullName}</p>
                  <p className="truncate text-xs text-ink-500">{user?.email}</p>
                </div>
                <button
                  onClick={() => { setProfileOpen(false); navigate('/profile'); }}
                  className="flex w-full items-center gap-2.5 px-4 py-2.5 text-left text-sm text-ink-700 hover:bg-surface-50"
                >
                  <UserCircle size={16} /> View Profile
                </button>
                <button
                  onClick={() => { setProfileOpen(false); navigate('/login'); }}
                  className="flex w-full items-center gap-2.5 px-4 py-2.5 text-left text-sm text-danger-600 hover:bg-danger-50"
                >
                  <LogOut size={16} /> Logout
                </button>
              </div>
            )}
          </div>
        </div>
      </header>

      {paletteOpen && (
        <div className="fixed inset-0 z-50 flex items-start justify-center px-4 pt-24">
          <div className="absolute inset-0 bg-ink-900/40 backdrop-blur-[2px]" onClick={() => setPaletteOpen(false)} />
          <div className="relative w-full max-w-xl animate-fadeIn card overflow-hidden shadow-card">
            <div className="flex items-center gap-3 border-b border-surface-border px-4 py-3.5">
              <Search size={17} className="text-ink-400" />
              <input
                autoFocus
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search by Customer ID, name, or try 'High Risk Customers'…"
                className="flex-1 bg-transparent text-sm text-ink-900 outline-none placeholder:text-ink-300"
              />
              <kbd className="rounded-md border border-surface-border px-1.5 py-0.5 text-[10px] font-semibold text-ink-400">Esc</kbd>
            </div>
            <div className="max-h-96 overflow-y-auto p-2">
              {query.trim() === '' ? (
                <>
                  <p className="px-2.5 pb-1.5 pt-2 text-[11px] font-bold uppercase tracking-wide text-ink-300">Recent Searches</p>
                  {recent.map((r) => (
                    <button
                      key={r}
                      onClick={() => (r.startsWith('CUST') ? goToCustomer(r) : runSuggested(r))}
                      className="flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2.5 text-left text-sm text-ink-700 hover:bg-surface-50"
                    >
                      <Search size={14} className="text-ink-300" /> {r}
                    </button>
                  ))}
                  <p className="px-2.5 pb-1.5 pt-3 text-[11px] font-bold uppercase tracking-wide text-ink-300">Suggested</p>
                  {SUGGESTED.map((s) => (
                    <button
                      key={s}
                      onClick={() => runSuggested(s)}
                      className="flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2.5 text-left text-sm text-ink-700 hover:bg-surface-50"
                    >
                      <Command size={14} className="text-ink-300" /> {s}
                    </button>
                  ))}
                </>
              ) : results.length > 0 ? (
                results.map((c) => (
                  <button
                    key={c.customerId}
                    onClick={() => goToCustomer(c.customerId)}
                    className="flex w-full items-center justify-between gap-3 rounded-xl px-2.5 py-2.5 text-left hover:bg-surface-50"
                  >
                    <div className="min-w-0">
                      <p className="truncate text-sm font-semibold text-ink-900">{c.name} · {c.customerId}</p>
                      <p className="truncate text-xs text-ink-500">{c.email}</p>
                    </div>
                    <div className="flex shrink-0 items-center gap-2">
                      <span className="text-xs font-semibold text-ink-500">{formatPercent(c.churnProbability)}</span>
                      <RiskBadge level={c.riskLevel} size="sm" />
                    </div>
                  </button>
                ))
              ) : (
                <p className="px-2.5 py-8 text-center text-sm text-ink-400">No matches for "{query}"</p>
              )}
            </div>
          </div>
        </div>
      )}
    </>
  );
}
