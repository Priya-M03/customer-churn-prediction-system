import { delay } from './api';
import { MOCK_CUSTOMERS } from '@/data/mockCustomers';

function churnRateBy<K extends keyof typeof MOCK_CUSTOMERS[number]>(key: K) {
  const groups: Record<string, { total: number; churn: number }> = {};
  MOCK_CUSTOMERS.forEach((c) => {
    const k = String(c[key]);
    if (!groups[k]) groups[k] = { total: 0, churn: 0 };
    groups[k].total += 1;
    if (c.willChurn) groups[k].churn += 1;
  });
  return Object.entries(groups).map(([name, v]) => ({ name, rate: +((v.churn / v.total) * 100).toFixed(1) }));
}

export async function getAnalytics() {
  await delay(600);

  const tenureBuckets = [
    { name: '0–6 mo', min: 0, max: 6 },
    { name: '7–12 mo', min: 7, max: 12 },
    { name: '13–24 mo', min: 13, max: 24 },
    { name: '25–48 mo', min: 25, max: 48 },
    { name: '49+ mo', min: 49, max: 999 },
  ].map((b) => {
    const inBucket = MOCK_CUSTOMERS.filter((c) => c.tenureMonths >= b.min && c.tenureMonths <= b.max);
    const churn = inBucket.filter((c) => c.willChurn).length;
    return { name: b.name, rate: inBucket.length ? +((churn / inBucket.length) * 100).toFixed(1) : 0 };
  });

  const chargeBuckets = [
    { name: '<$40', min: 0, max: 40 },
    { name: '$40–70', min: 40, max: 70 },
    { name: '$70–100', min: 70, max: 100 },
    { name: '$100+', min: 100, max: 999 },
  ].map((b) => {
    const inBucket = MOCK_CUSTOMERS.filter((c) => c.monthlyCharges >= b.min && c.monthlyCharges < b.max);
    const churn = inBucket.filter((c) => c.willChurn).length;
    return { name: b.name, rate: inBucket.length ? +((churn / inBucket.length) * 100).toFixed(1) : 0 };
  });

  return {
    byContract: churnRateBy('contract'),
    byPayment: churnRateBy('paymentMethod'),
    byInternet: churnRateBy('internetService'),
    bySatisfaction: [1, 2, 3, 4, 5].map((s) => {
      const inBucket = MOCK_CUSTOMERS.filter((c) => c.satisfaction === s);
      const churn = inBucket.filter((c) => c.willChurn).length;
      return { name: `${s} ★`, rate: inBucket.length ? +((churn / inBucket.length) * 100).toFixed(1) : 0 };
    }),
    byTenure: tenureBuckets,
    byCharges: chargeBuckets,
    overTime: [
      { month: 'Mar', rate: 24 }, { month: 'Apr', rate: 26 }, { month: 'May', rate: 22 },
      { month: 'Jun', rate: 27 }, { month: 'Jul', rate: 25 }, { month: 'Aug', rate: 28 },
    ],
  };
}
