export type RiskLevel = 'High' | 'Medium' | 'Low';
export type Contract = 'Month-to-month' | 'One year' | 'Two year';
export type PaymentMethod = 'Credit Card' | 'UPI' | 'Net Banking' | 'Debit Card';
export type YesNo = 'Yes' | 'No';
export type RecommendedActionType =
  | 'Send Offer'
  | 'Call / Follow Up'
  | 'Upgrade Plan'
  | 'Discount'
  | 'Loyalty Reward'
  | 'No Action';

export interface Customer {
  customerId: string;
  name: string;
  email: string;
  phone: string;
  age: number;
  gender: 'Male' | 'Female' | 'Other';
  education: string;
  maritalStatus: string;
  dependents: number;
  tenureMonths: number;
  contract: Contract;
  paymentMethod: PaymentMethod;
  paperlessBilling: YesNo;
  internetService: 'Fiber' | 'DSL' | 'None';
  phoneService: YesNo;
  onlineSecurity: YesNo;
  onlineBackup: YesNo;
  deviceProtection: YesNo;
  techSupport: YesNo;
  streamingTv: YesNo;
  streamingMovies: YesNo;
  annualIncome: number;
  monthlyCharges: number;
  totalCharges: number;
  satisfaction: number; // 1-5
  complaints: number;
  serviceCalls: number;
  latePayments: number;
  avgMonthlyGb: number;
  daysSinceLastInteraction: number;
  creditScore: number;
  churnProbability: number; // 0-1
  riskLevel: RiskLevel;
  willChurn: boolean;
  lastPredictionDate: string;
  recommendedAction: RecommendedActionType;
  recommendedOffer: string;
  reasonCode: string;
  retentionPriority: number; // 0-100
  drivers: { label: string; weight: number }[];
  offerStatus?: 'None' | 'Sent' | 'Accepted' | 'Declined';
  estimatedValue: number; // annualized customer value in INR
}

export interface PredictionRun {
  id: string;
  date: string;
  type: 'Individual' | 'CSV Batch';
  records: number;
  high: number;
  medium: number;
  low: number;
  status: 'Completed' | 'Failed' | 'Processing';
  fileName?: string;
}

export interface Notification {
  id: string;
  title: string;
  time: string;
  read: boolean;
}

export interface DashboardStats {
  totalPredictions: number;
  totalPredictionsChange: number;
  highRisk: number;
  highRiskChange: number;
  mediumRisk: number;
  mediumRiskChange: number;
  lowRisk: number;
  lowRiskChange: number;
  riskDistribution: { name: string; value: number; color: string }[];
  trend: { month: string; predictions: number; churnRate: number; highRisk: number }[];
}

export interface RetentionStats {
  atRisk: number;
  offersSent: number;
  offersAccepted: number;
  churnPrevented: number;
  revenueSaved: number;
}

export interface User {
  fullName: string;
  email: string;
  organization: string;
  role: string;
  createdAt: string;
  lastLogin: string;
  totalPredictions: number;
}
