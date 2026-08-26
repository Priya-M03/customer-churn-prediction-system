import { Navigate, Outlet } from 'react-router-dom';
import { useAuth } from '@/hooks/useAuth';

export default function ProtectedRoute() {
  const { isAuthenticated, isLoading } = useAuth();
  if (isLoading) {
    return <div className="grid min-h-screen place-items-center text-sm text-ink-400">Loading ChurnPredict AI…</div>;
  }
  if (!isAuthenticated) return <Navigate to="/login" replace />;
  return <Outlet />;
}
