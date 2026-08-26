import { delay, USE_MOCKS } from './api';
import type { User } from '@/types';

const MOCK_USER: User = {
  fullName: 'Ananya Krishnan',
  email: 'ananya.krishnan@churnpredict.ai',
  organization: 'NimbusTel Communications',
  role: 'Customer Success Analyst',
  createdAt: '2025-11-02T00:00:00.000Z',
  lastLogin: new Date().toISOString(),
  totalPredictions: 1250,
};

export async function login(email: string, password: string): Promise<{ token: string; user: User }> {
  if (USE_MOCKS) {
    await delay(900);
    if (!email || !password) throw new Error('Email and password are required.');
    if (password.length < 4) throw new Error('Invalid email or password.');
    return { token: 'mock-jwt-token', user: { ...MOCK_USER, email } };
  }
  throw new Error('Real API not configured yet.');
}

export async function signup(fullName: string, email: string, password: string): Promise<{ token: string; user: User }> {
  if (USE_MOCKS) {
    await delay(1100);
    if (!fullName || !email || password.length < 6) throw new Error('Please complete all fields correctly.');
    return { token: 'mock-jwt-token', user: { ...MOCK_USER, fullName, email, totalPredictions: 0 } };
  }
  throw new Error('Real API not configured yet.');
}

export async function getCurrentUser(): Promise<User> {
  if (USE_MOCKS) {
    await delay(300);
    return MOCK_USER;
  }
  throw new Error('Real API not configured yet.');
}

export async function updateProfile(patch: Partial<User>): Promise<User> {
  await delay(600);
  return { ...MOCK_USER, ...patch };
}
