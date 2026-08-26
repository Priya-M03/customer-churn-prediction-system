import { useState } from 'react';
import { Outlet, useLocation } from 'react-router-dom';
import Sidebar from './Sidebar';
import Header from './Header';

const TITLES: { match: RegExp; title: string }[] = [
  { match: /^\/dashboard/, title: 'Dashboard' },
  { match: /^\/prediction\/new/, title: 'New Prediction' },
  { match: /^\/prediction\/results/, title: 'Prediction Results' },
  { match: /^\/prediction\/history/, title: 'Prediction History' },
  { match: /^\/customers\/search/, title: 'Search Customer' },
  { match: /^\/customers\//, title: 'Customer Details' },
  { match: /^\/retention/, title: 'Retention Center' },
  { match: /^\/scenario/, title: 'Scenario Analysis' },
  { match: /^\/profile/, title: 'User Profile' },
  { match: /^\/settings/, title: 'Settings' },
];

export default function AppLayout() {
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const location = useLocation();
  const title = TITLES.find((t) => t.match.test(location.pathname))?.title ?? 'ChurnPredict AI';

  return (
    <div className="app-shell flex min-h-screen bg-surface-50">
      <Sidebar
        collapsed={collapsed}
        onToggleCollapse={() => setCollapsed((c) => !c)}
        mobileOpen={mobileOpen}
        onCloseMobile={() => setMobileOpen(false)}
      />
      <div className="flex min-w-0 flex-1 flex-col">
        <Header onOpenMobileMenu={() => setMobileOpen(true)} title={title} />
        <main className="flex-1 px-4 py-6 sm:px-6 lg:px-8">
          <div className="mx-auto max-w-[1400px] animate-fadeIn">
            <Outlet />
          </div>
        </main>
      </div>
    </div>
  );
}
