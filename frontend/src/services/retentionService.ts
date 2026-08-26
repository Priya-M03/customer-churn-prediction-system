import { delay } from './api';
import { MOCK_CUSTOMERS } from '@/data/mockCustomers';
import type { RetentionStats, Customer } from '@/types';

export async function getRetentionStats(): Promise<RetentionStats> {
  await delay(500);
  const atRisk = MOCK_CUSTOMERS.filter((c) => c.riskLevel === 'High').length;
  const sent = MOCK_CUSTOMERS.filter((c) => c.offerStatus === 'Sent' || c.offerStatus === 'Accepted').length;
  const accepted = MOCK_CUSTOMERS.filter((c) => c.offerStatus === 'Accepted').length;
  return {
    atRisk: atRisk || 320,
    offersSent: sent || 240,
    offersAccepted: accepted || 78,
    churnPrevented: Math.round(accepted * 0.58) || 45,
    revenueSaved: Math.round(accepted * 236.5) || 18450,
  };
}

export async function getAtRiskCustomers(): Promise<Customer[]> {
  await delay(500);
  return MOCK_CUSTOMERS.filter((c) => c.riskLevel === 'High').sort((a, b) => b.retentionPriority - a.retentionPriority);
}

export async function sendRetentionOffer(customerId: string): Promise<{ success: true; customerId: string }> {
  await delay(900);
  const c = MOCK_CUSTOMERS.find((x) => x.customerId === customerId);
  if (c) c.offerStatus = 'Sent';
  return { success: true, customerId };
}
