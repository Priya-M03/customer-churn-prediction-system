import { useState, FormEvent } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { Eye, EyeOff, ShieldCheck, ArrowRight, Smartphone, Radio, Wifi, ShieldAlert, UsersRound } from 'lucide-react';
import { useAuth } from '@/hooks/useAuth';
import { useToast } from '@/hooks/useToast';

export default function Login() {
  const { login } = useAuth();
  const { showToast } = useToast();
  const navigate = useNavigate();
  const [email, setEmail] = useState('demo@churnpredict.ai');
  const [password, setPassword] = useState('demo1234');
  const [showPw, setShowPw] = useState(false);
  const [remember, setRemember] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setError('');
    if (!email || !password) { setError('Please enter both email and password.'); return; }
    setLoading(true);
    try {
      await login(email, password);
      showToast('Welcome back! Login successful.', 'success');
      navigate('/dashboard');
    } catch (err: any) {
      setError(err.message || 'Something went wrong. Please try again.');
    } finally { setLoading(false); }
  }

  const signals = [
    { icon: Smartphone, label: 'Subscriber data' },
    { icon: Radio, label: 'Usage signals' },
    { icon: ShieldAlert, label: 'Risk detection' },
    { icon: UsersRound, label: 'Retention action' },
  ];

  return (
    <div className="login-page login-viewport">
      <div className="login-grid" />
      <div className="login-scanline" />
      <div className="login-orb login-orb-one" />
      <div className="login-orb login-orb-two" />

      <div className="login-ambient login-ambient-a" />
      <div className="login-ambient login-ambient-b" />
      <div className="login-signal-lines" aria-hidden="true">
        <span /><span /><span /><span /><span />
      </div>

      <div className="login-inner">
        <header className="login-header">
          <div className="flex items-center gap-3">
            <div className="login-brand-icon"><ShieldCheck size={21} /></div>
            <div>
              <p className="font-display text-sm font-bold text-white">ChurnPredict AI</p>
              <p className="text-[10px] font-medium tracking-[0.16em] text-slate-500">TELECOM CHURN INTELLIGENCE</p>
            </div>
          </div>
          <div className="login-status"><span /> AI systems ready</div>
        </header>

        <main className="login-main">
          <section className="login-copy">
            <div className="login-kicker"><Radio size={14} /> Telecom customer intelligence</div>
            <h1 className="login-title">
              Predict churn.<br />
              <span className="login-gradient-text">Protect customers.</span>
            </h1>
            <p className="login-description">Turn subscriber behavior, service usage and billing signals into clear churn-risk decisions.</p>

            <div className="login-signal-row">
              {signals.map(({ icon: Icon, label }, index) => (
                <div key={label} className="login-signal-pill" style={{ animationDelay: `${index * 80}ms` }}>
                  <span className="login-signal-icon"><Icon size={15} /></span>
                  <span>{label}</span>
                </div>
              ))}
            </div>
          </section>

          <section className="login-form-wrap">
            <div className="login-form-shell">
              <div className="login-form-topline"><Wifi size={15} /> Secure workspace access</div>
              <div className="mb-6">
                <h2 className="font-display text-3xl font-bold tracking-tight text-white">Welcome back</h2>
                <p className="mt-2 text-sm leading-6 text-slate-400">Sign in to continue to your churn intelligence workspace.</p>
              </div>

              <form onSubmit={handleSubmit} className="space-y-4">
                <div>
                  <label className="login-label" htmlFor="email">Email</label>
                  <input id="email" type="email" value={email} onChange={(e) => setEmail(e.target.value)} placeholder="you@company.com" className="login-input" autoComplete="email" />
                </div>
                <div>
                  <label className="login-label" htmlFor="password">Password</label>
                  <div className="relative">
                    <input id="password" type={showPw ? 'text' : 'password'} value={password} onChange={(e) => setPassword(e.target.value)} placeholder="••••••••" className="login-input pr-11" autoComplete="current-password" />
                    <button type="button" onClick={() => setShowPw(v => !v)} className="absolute right-3 top-1/2 -translate-y-1/2 text-slate-500 transition hover:text-violet-300">{showPw ? <EyeOff size={17} /> : <Eye size={17} />}</button>
                  </div>
                </div>

                {error && <div className="rounded-xl border border-rose-400/20 bg-rose-400/[0.07] px-3.5 py-2.5 text-sm text-rose-300">{error}</div>}

                <div className="flex items-center justify-between text-sm">
                  <label className="flex cursor-pointer items-center gap-2 text-slate-400">
                    <input type="checkbox" checked={remember} onChange={(e) => setRemember(e.target.checked)} className="h-4 w-4 rounded border-white/10 bg-white/[0.04] text-violet-500 focus:ring-violet-400" />
                    Remember me
                  </label>
                  <button type="button" className="font-semibold text-violet-300 transition hover:text-violet-200">Forgot Password?</button>
                </div>

                <button type="submit" disabled={loading} className="login-submit w-full">
                  {loading ? <><span className="h-4 w-4 animate-spin rounded-full border-2 border-white/30 border-t-white" /> Signing in…</> : <>Login <ArrowRight size={17} /></>}
                </button>
              </form>

              <p className="mt-5 text-center text-sm text-slate-500">Don't have an account? <Link to="/signup" className="font-semibold text-violet-300 transition hover:text-violet-200">Sign up</Link></p>
            </div>
          </section>
        </main>

        <footer className="login-footer">
          <span>Protected customer intelligence</span>
          <span className="login-footer-dot" />
          <span>Secure access</span>
          <span className="login-footer-dot" />
          <span>Retention focused</span>
        </footer>
      </div>
    </div>
  );
}
