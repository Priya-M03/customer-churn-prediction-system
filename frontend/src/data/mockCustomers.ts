import type { Customer, Contract, PaymentMethod, RecommendedActionType, RiskLevel } from '@/types';

// Deterministic seeded RNG so mock data is stable across reloads within a session
function mulberry32(seed: number) {
  return function () {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rand = mulberry32(42);
const pick = <T,>(arr: T[]): T => arr[Math.floor(rand() * arr.length)];
const randInt = (min: number, max: number) => Math.floor(rand() * (max - min + 1)) + min;
const randFloat = (min: number, max: number, dp = 1) => +(rand() * (max - min) + min).toFixed(dp);

const FIRST_NAMES = ['Aarav', 'Vivaan', 'Ishaan', 'Ananya', 'Diya', 'Priya', 'Rohan', 'Kabir', 'Meera', 'Sara',
  'Arjun', 'Neha', 'Karan', 'Isha', 'Aditya', 'Riya', 'Vikram', 'Tanya', 'Nikhil', 'Pooja', 'Rahul', 'Sneha',
  'Amit', 'Divya', 'Suresh', 'Kavya', 'Manish', 'Anjali', 'Rajesh', 'Shreya'];
const LAST_NAMES = ['Sharma', 'Verma', 'Iyer', 'Nair', 'Gupta', 'Reddy', 'Kumar', 'Singh', 'Das', 'Rao',
  'Menon', 'Joshi', 'Malhotra', 'Chawla', 'Pillai', 'Bhatt', 'Kapoor', 'Chopra', 'Bose', 'Pandey'];
const EDUCATION = ['High School', "Bachelor's", "Master's", 'PhD', 'Diploma'];
const MARITAL = ['Single', 'Married', 'Divorced'];
const CONTRACTS: Contract[] = ['Month-to-month', 'One year', 'Two year'];
const PAYMENTS: PaymentMethod[] = ['Credit Card', 'UPI', 'Net Banking', 'Debit Card'];
const YN = () => (rand() > 0.5 ? 'Yes' : 'No') as 'Yes' | 'No';

function riskFromProbability(p: number): RiskLevel {
  if (p >= 0.66) return 'High';
  if (p >= 0.33) return 'Medium';
  return 'Low';
}

function actionForRisk(risk: RiskLevel, contract: Contract): { action: RecommendedActionType; offer: string; reason: string } {
  if (risk === 'High') {
    if (contract === 'Month-to-month') return { action: 'Discount', offer: '20% discount for 3 months', reason: 'High churn probability + month-to-month contract + high monthly charges' };
    return { action: 'Call / Follow Up', offer: 'Priority retention call within 48 hours', reason: 'High churn probability despite fixed-term contract' };
  }
  if (risk === 'Medium') return { action: 'Upgrade Plan', offer: 'Complimentary plan upgrade for 1 month', reason: 'Moderate churn signals from service usage patterns' };
  return { action: 'No Action', offer: '—', reason: 'Low churn risk, stable engagement' };
}

function buildDrivers(c: Partial<Customer>): { label: string; weight: number }[] {
  const factors: { label: string; weight: number }[] = [
    { label: 'Month-to-month Contract', weight: c.contract === 'Month-to-month' ? randInt(70, 95) : randInt(10, 30) },
    { label: 'High Monthly Charges', weight: (c.monthlyCharges ?? 0) > 75 ? randInt(60, 90) : randInt(15, 35) },
    { label: 'Low Satisfaction', weight: (c.satisfaction ?? 5) <= 2 ? randInt(65, 92) : randInt(10, 30) },
    { label: 'Frequent Service Calls', weight: (c.serviceCalls ?? 0) > 3 ? randInt(55, 88) : randInt(8, 28) },
    { label: 'Late Payments', weight: (c.latePayments ?? 0) > 1 ? randInt(45, 80) : randInt(5, 25) },
  ];
  return factors.sort((a, b) => b.weight - a.weight);
}

function generateCustomer(i: number): Customer {
  const contract = pick(CONTRACTS);
  const tenureMonths = randInt(1, 72);
  const monthlyCharges = randFloat(19, 129, 2);
  const satisfaction = randInt(1, 5);
  const serviceCalls = randInt(0, 8);
  const latePayments = randInt(0, 5);
  const complaints = randInt(0, 4);

  // Weighted churn probability influenced by realistic factors
  let score = 0.12;
  if (contract === 'Month-to-month') score += 0.28;
  else if (contract === 'One year') score += 0.08;
  score += (5 - satisfaction) * 0.07;
  score += Math.min(serviceCalls, 6) * 0.035;
  score += Math.min(latePayments, 4) * 0.04;
  score += monthlyCharges > 90 ? 0.12 : monthlyCharges > 60 ? 0.05 : 0;
  score += tenureMonths < 6 ? 0.15 : tenureMonths < 18 ? 0.05 : -0.08;
  score += (rand() - 0.5) * 0.18;
  const churnProbability = Math.min(0.98, Math.max(0.02, +score.toFixed(3)));
  const riskLevel = riskFromProbability(churnProbability);

  const first = pick(FIRST_NAMES);
  const last = pick(LAST_NAMES);
  const name = `${first} ${last}`;
  const totalCharges = +(monthlyCharges * tenureMonths).toFixed(2);
  const { action, offer, reason } = actionForRisk(riskLevel, contract);

  const partial: Partial<Customer> = { contract, monthlyCharges, satisfaction, serviceCalls, latePayments };
  const value = Math.min(100, (totalCharges / 6000) * 60 + monthlyCharges / 2);
  const retentionPriority = Math.round(Math.min(100, churnProbability * 70 + value * 0.3));
  const estimatedValue = Math.round(monthlyCharges * 12 * 83); // annualized value in INR (approx USD->INR)

  const daysAgo = randInt(0, 29);
  const d = new Date();
  d.setDate(d.getDate() - daysAgo);
  const phone = `+91 ${randInt(70000, 99999)} ${randInt(10000, 99999)}`;

  return {
    customerId: `CUST${10000 + i}`,
    name,
    email: `${first.toLowerCase()}.${last.toLowerCase()}${i}@mailbox.in`,
    phone,
    age: randInt(19, 68),
    gender: pick(['Male', 'Female', 'Other']),
    education: pick(EDUCATION),
    maritalStatus: pick(MARITAL),
    dependents: randInt(0, 3),
    tenureMonths,
    contract,
    paymentMethod: pick(PAYMENTS),
    paperlessBilling: YN(),
    internetService: pick(['Fiber', 'DSL', 'None']),
    phoneService: YN(),
    onlineSecurity: YN(),
    onlineBackup: YN(),
    deviceProtection: YN(),
    techSupport: YN(),
    streamingTv: YN(),
    streamingMovies: YN(),
    annualIncome: randInt(240000, 2400000),
    monthlyCharges,
    totalCharges,
    satisfaction,
    complaints,
    serviceCalls,
    latePayments,
    avgMonthlyGb: randInt(2, 500),
    daysSinceLastInteraction: randInt(0, 90),
    creditScore: randInt(560, 830),
    churnProbability,
    riskLevel,
    willChurn: churnProbability >= 0.5,
    lastPredictionDate: d.toISOString(),
    recommendedAction: action,
    recommendedOffer: offer,
    reasonCode: reason,
    retentionPriority,
    drivers: buildDrivers(partial),
    offerStatus: riskLevel === 'High' ? pick<'None' | 'Sent' | 'Accepted' | 'Declined'>(['None', 'None', 'Sent', 'Accepted']) : 'None',
    estimatedValue,
  };
}

export const MOCK_CUSTOMERS: Customer[] = Array.from({ length: 240 }, (_, i) => generateCustomer(i));

export function getCustomerById(id: string): Customer | undefined {
  return MOCK_CUSTOMERS.find((c) => c.customerId.toLowerCase() === id.toLowerCase());
}
