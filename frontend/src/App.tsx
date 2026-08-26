import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { AuthProvider } from '@/hooks/useAuth';
import { ToastProvider } from '@/hooks/useToast';
import ProtectedRoute from '@/routes/ProtectedRoute';
import AppLayout from '@/components/layout/AppLayout';

import Login from '@/pages/auth/Login';
import Signup from '@/pages/auth/Signup';
import Dashboard from '@/pages/dashboard/Dashboard';
import NewPrediction from '@/pages/prediction/NewPrediction';
import CsvPrediction from '@/pages/prediction/CsvPrediction';
import PredictionResults from '@/pages/prediction/PredictionResults';
import PredictionHistory from '@/pages/prediction/PredictionHistory';
import SearchCustomer from '@/pages/customers/SearchCustomer';
import CustomerDetails from '@/pages/customers/CustomerDetails';
import Retention from '@/pages/retention/Retention';
import ScenarioAnalysis from '@/pages/scenario/ScenarioAnalysis';
import Profile from '@/pages/profile/Profile';
import Settings from '@/pages/settings/Settings';

export default function App() {
  return (
    <BrowserRouter>
      <AuthProvider>
        <ToastProvider>
          <Routes>
            <Route path="/login" element={<Login />} />
            <Route path="/signup" element={<Signup />} />

            <Route element={<ProtectedRoute />}>
              <Route element={<AppLayout />}>
                <Route path="/dashboard" element={<Dashboard />} />
                <Route path="/prediction/new" element={<NewPrediction />} />
                <Route path="/prediction/upload" element={<CsvPrediction />} />
                <Route path="/prediction/results" element={<PredictionResults />} />
                <Route path="/prediction/history" element={<PredictionHistory />} />
                <Route path="/customers/search" element={<SearchCustomer />} />
                <Route path="/customers/:id" element={<CustomerDetails />} />
                <Route path="/retention" element={<Retention />} />
                <Route path="/scenario" element={<ScenarioAnalysis />} />
                <Route path="/profile" element={<Profile />} />
                <Route path="/settings" element={<Settings />} />
              </Route>
            </Route>

            <Route path="/" element={<Navigate to="/dashboard" replace />} />
            <Route path="*" element={<Navigate to="/dashboard" replace />} />
          </Routes>
        </ToastProvider>
      </AuthProvider>
    </BrowserRouter>
  );
}
