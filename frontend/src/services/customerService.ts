import { apiFetch, ApiError, buildQuery, ENDPOINTS } from './api';
import type { Customer, RiskLevel, Contract, PaymentMethod } from '@/types';

export type TenureBucket = '0-6 months' | '7-12 months' | '13-24 months' | '25+ months';

export interface SearchFilters {
  query?: string;
  risk?: RiskLevel | 'All';
  contract?: Contract | 'All';
  paymentMethod?: PaymentMethod | 'All';
  tenure?: TenureBucket | 'All';
  churnStatus?: 'Will Churn' | 'Will Stay' | 'All';
  sortBy?: 'probability' | 'name' | 'tenure';
}

interface CustomerListResponse {
  items: Customer[];
  total: number;
  page: number;
  limit: number;
}

export async function searchCustomers(filters: SearchFilters): Promise<Customer[]> {
  const qs = buildQuery({
    q: filters.query,
    risk: filters.risk,
    contract: filters.contract,
    paymentMethod: filters.paymentMethod,
    tenure: filters.tenure,
    churnStatus: filters.churnStatus,
    sortBy: filters.sortBy,
    limit: 500,
  });
  const res = await apiFetch<CustomerListResponse>(`${ENDPOINTS.customers}${qs}`);
  return res.items;
}

export async function getCustomer(id: string): Promise<Customer | null> {
  try {
    return await apiFetch<Customer>(ENDPOINTS.customerById(id));
  } catch (e) {
    if (e instanceof ApiError && e.status === 404) return null;
    throw e;
  }
}

export async function predictIndividual(input: Partial<Customer>): Promise<Customer> {
  const payload = { customer_id: input.customerId, features: { ...input } };
  const res: any = await apiFetch(ENDPOINTS.predict, { method: 'POST', body: JSON.stringify(payload) });

  const probability = (res.calibrated_probability ?? res.raw_probability) as number ?? 0;

  const drivers: { label: string; weight: number }[] = [];
  if (res.explanation) {
    const pos = res.explanation.top_positive_factors || [];
    const neg = res.explanation.top_negative_factors || [];
    const combined = [...pos, ...neg];
    for (const f of combined) {
      drivers.push({ label: `${f.feature}${f.value !== undefined && f.value !== null ? `: ${f.value}` : ''}`, weight: f.shap_value });
    }
  }

  const merged: Customer = {
    customerId: res.customer_id || input.customerId || `CUST${Math.floor(10000 + Math.random() * 89999)}`,
    name: input.name || '',
    email: input.email || '',
    phone: input.phone || '',
    age: (input.age as number) || 0,
    gender: (input.gender as any) || 'Other',
    education: (input.education as string) || '',
    maritalStatus: (input.maritalStatus as string) || '',
    dependents: (input.dependents as number) || 0,
    tenureMonths: (input.tenureMonths as number) || 0,
    contract: (input.contract as any) || 'Month-to-month',
    paymentMethod: (input.paymentMethod as any) || 'Credit Card',
    paperlessBilling: (input.paperlessBilling as any) || 'Yes',
    internetService: (input.internetService as any) || 'Fiber',
    phoneService: (input.phoneService as any) || 'Yes',
    onlineSecurity: (input.onlineSecurity as any) || 'Yes',
    onlineBackup: (input.onlineBackup as any) || 'Yes',
    deviceProtection: (input.deviceProtection as any) || 'Yes',
    techSupport: (input.techSupport as any) || 'Yes',
    streamingTv: (input.streamingTv as any) || 'Yes',
    streamingMovies: (input.streamingMovies as any) || 'Yes',
    annualIncome: (input.annualIncome as number) || 0,
    monthlyCharges: (input.monthlyCharges as number) || 0,
    totalCharges: (input.totalCharges as number) || 0,
    satisfaction: (input.satisfaction as number) || 3,
    complaints: (input.complaints as number) || 0,
    serviceCalls: (input.serviceCalls as number) || 0,
    latePayments: (input.latePayments as number) || 0,
    avgMonthlyGb: (input.avgMonthlyGb as number) || 0,
    daysSinceLastInteraction: (input.daysSinceLastInteraction as number) || 0,
    creditScore: (input.creditScore as number) || 0,
    churnProbability: probability,
    riskLevel: (res.risk_level as RiskLevel) || 'Low',
    willChurn: res.prediction === 1,
    lastPredictionDate: new Date().toISOString(),
    recommendedAction: 'No Action',
    recommendedOffer: '',
    reasonCode: '',
    retentionPriority: 50,
    drivers,
    offerStatus: 'None',
    estimatedValue: 0,
  };

  return merged;
}
