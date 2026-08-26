import { NavLink, useNavigate } from 'react-router-dom';
import clsx from 'clsx';
import {
  LayoutDashboard, Sparkles, History, Search, ShieldAlert,
  SlidersHorizontal, UserCircle, Settings, LogOut, ChevronsLeft, ChevronsRight, X,
} from 'lucide-react';
import Logo from '@/components/common/Logo';
import { useAuth } from '@/hooks/useAuth';

interface NavItem { label: string; to: string; icon: React.ReactNode; }
interface NavGroup { heading: string; items: NavItem[]; }

const GROUPS: NavGroup[] = [
  { heading: 'Overview', items: [{ label: 'Dashboard', to: '/dashboard', icon: <LayoutDashboard size={18} /> }] },
  {
    heading: 'Prediction',
    items: [
      { label: 'New Prediction', to: '/prediction/new', icon: <Sparkles size={18} /> },
      { label: 'Prediction History', to: '/prediction/history', icon: <History size={18} /> },
    ],
  },
  { heading: 'Customers', items: [{ label: 'Search Customer', to: '/customers/search', icon: <Search size={18} /> }] },
  {
    heading: 'Retention',
    items: [{ label: 'At-Risk Customers', to: '/retention', icon: <ShieldAlert size={18} /> }],
  },
  { heading: 'Analytics', items: [{ label: 'Scenario Analysis', to: '/scenario', icon: <SlidersHorizontal size={18} /> }] },
  { heading: 'Account', items: [{ label: 'User Profile', to: '/profile', icon: <UserCircle size={18} /> }, { label: 'Settings', to: '/settings', icon: <Settings size={18} /> }] },
];

interface SidebarProps {
  collapsed: boolean;
  onToggleCollapse: () => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

export default function Sidebar({ collapsed, onToggleCollapse, mobileOpen, onCloseMobile }: SidebarProps) {
  const { logout } = useAuth();
  const navigate = useNavigate();

  const handleLogout = () => {
    logout();
    navigate('/login');
  };

  const content = (
    <div className="flex h-full flex-col sidebar-shell">
      <div className="flex items-center justify-between px-4 py-5">
        <Logo collapsed={collapsed} />
        <button onClick={onCloseMobile} className="rounded-lg p-1 text-ink-400 hover:bg-surface-100 lg:hidden">
          <X size={18} />
        </button>
      </div>

      <nav className="flex-1 overflow-y-auto px-3 pb-4">
        {GROUPS.map((group) => (
          <div key={group.heading} className="mb-5">
            {!collapsed && (
              <p className="mb-1.5 px-2.5 text-[10.5px] font-bold uppercase tracking-wider text-ink-300">{group.heading}</p>
            )}
            <div className="flex flex-col gap-0.5">
              {group.items.map((item) => (
                <NavLink
                  key={item.to}
                  to={item.to}
                  onClick={onCloseMobile}
                  className={({ isActive }) =>
                    clsx(
                      'group flex items-center gap-3 rounded-xl px-2.5 py-2.5 text-sm font-medium transition-all',
                      isActive ? 'bg-primary-50 text-primary-600' : 'text-ink-500 hover:bg-surface-100 hover:text-ink-900'
                    )
                  }
                  title={collapsed ? item.label : undefined}
                >
                  {({ isActive }) => (
                    <>
                      <span className={clsx('shrink-0 transition-colors', isActive ? 'text-primary-600' : 'text-ink-400 group-hover:text-ink-700')}>
                        {item.icon}
                      </span>
                      {!collapsed && <span className="truncate">{item.label}</span>}
                    </>
                  )}
                </NavLink>
              ))}
            </div>
          </div>
        ))}
      </nav>

      <div className="border-t border-surface-border p-3">
        <button
          onClick={handleLogout}
          className="flex w-full items-center gap-3 rounded-xl px-2.5 py-2.5 text-sm font-medium text-ink-500 transition-colors hover:bg-danger-50 hover:text-danger-600"
          title={collapsed ? 'Logout' : undefined}
        >
          <LogOut size={18} className="shrink-0" />
          {!collapsed && <span>Logout</span>}
        </button>
        <button
          onClick={onToggleCollapse}
          className="mt-1 hidden w-full items-center justify-center rounded-xl p-2.5 text-ink-400 transition-all hover:bg-surface-100 hover:text-ink-100 lg:flex"
        >
          {collapsed ? <ChevronsRight size={18} /> : <ChevronsLeft size={18} />}
        </button>
      </div>
    </div>
  );

  return (
    <>
      {/* Desktop sidebar */}
      <aside
        className={clsx(
          'sticky top-0 hidden h-screen shrink-0 border-r border-surface-border transition-all duration-200 lg:block sidebar-premium',
          collapsed ? 'w-[76px]' : 'w-[264px]'
        )}
      >
        {content}
      </aside>

      {/* Mobile drawer */}
      <div className={clsx('fixed inset-0 z-40 lg:hidden', mobileOpen ? 'pointer-events-auto' : 'pointer-events-none')}>
        <div
          className={clsx('absolute inset-0 bg-ink-900/40 transition-opacity', mobileOpen ? 'opacity-100' : 'opacity-0')}
          onClick={onCloseMobile}
        />
        <aside
          className={clsx(
            'absolute left-0 top-0 h-full w-[280px] shadow-card transition-transform duration-200 sidebar-premium',
            mobileOpen ? 'translate-x-0' : '-translate-x-full'
          )}
        >
          {content}
        </aside>
      </div>
    </>
  );
}
