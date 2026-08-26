// Centralized API configuration.
// Swap USE_MOCKS to false and implement the fetch calls below once the
// Python/ML backend is ready. All pages consume the service layer only —
// never call fetch() directly from a component.

export const API_BASE_URL = (import.meta as any).env?.VITE_API_BASE_URL || 'http://localhost:3000';
export const USE_MOCKS = true;

export const ENDPOINTS = {
  login: '/auth/login',
  signup: '/auth/signup',
  predict: '/predictions',
  predictCsv: '/predict/csv',
  predictions: '/predictions',
  customers: '/customers',
  customerSearch: '/customers/search',
  customerById: (id: string) => `/customers/${id}`,
  predictionsRecent: '/predictions/recent',
  dashboardStats: '/dashboard/stats',
  analytics: '/analytics',
  retention: '/retention',
  retentionAction: '/retention/action',
};

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export async function apiFetch<T>(path: string, options: RequestInit = {}): Promise<T> {
  const base = (API_BASE_URL || '').replace(/\/$/, '');
  const prefix = path.startsWith('/api') ? '' : '/api';
  const url = `${base}${path.startsWith('/') ? '' : '/'}${prefix}${path}`.replace(/\/\//g, '/').replace('http:/', 'http://');
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) throw new ApiError(res.status, `API error ${res.status}: ${res.statusText}`);
  return res.json();
}

export function buildQuery(params: Record<string, string | number | undefined | null>): string {
  const usp = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== '' && v !== 'All') usp.set(k, String(v));
  }
  const s = usp.toString();
  return s ? `?${s}` : '';
}

export const delay = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
