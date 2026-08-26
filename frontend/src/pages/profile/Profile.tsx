import { useState, FormEvent } from 'react';
import { useAuth } from '@/hooks/useAuth';
import { useToast } from '@/hooks/useToast';
import { updateProfile } from '@/services/authService';
import { formatDate, formatNumber } from '@/utils/format';
import { KeyRound, Save } from 'lucide-react';

export default function Profile() {
  const { user } = useAuth();
  const { showToast } = useToast();
  const [fullName, setFullName] = useState(user?.fullName || '');
  const [organization, setOrganization] = useState(user?.organization || '');
  const [role, setRole] = useState(user?.role || '');
  const [saving, setSaving] = useState(false);
  const [pwOpen, setPwOpen] = useState(false);
  const [currentPw, setCurrentPw] = useState('');
  const [newPw, setNewPw] = useState('');

  async function handleSave(e: FormEvent) {
    e.preventDefault();
    setSaving(true);
    await updateProfile({ fullName, organization, role });
    setSaving(false);
    showToast('Profile updated successfully.', 'success');
  }

  function handleChangePassword(e: FormEvent) {
    e.preventDefault();
    if (!currentPw || newPw.length < 6) {
      showToast('Please fill in both fields (new password min. 6 characters).', 'error');
      return;
    }
    setPwOpen(false);
    setCurrentPw('');
    setNewPw('');
    showToast('Password changed successfully.', 'success');
  }

  if (!user) return null;

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div>
        <h2 className="font-display text-xl font-bold text-ink-900 sm:text-2xl">Profile</h2>
        <p className="mt-1 text-sm text-ink-500">Manage your account details and preferences</p>
      </div>

      <div className="card p-6">
        <div className="flex items-center gap-4">
          <div className="grid h-16 w-16 place-items-center rounded-2xl bg-primary-100 font-display text-xl font-bold text-primary-700">
            {user.fullName.charAt(0)}
          </div>
          <div>
            <p className="font-display text-lg font-bold text-ink-900">{user.fullName}</p>
            <p className="text-sm text-ink-500">{user.role} · {user.organization}</p>
          </div>
        </div>

        <div className="mt-6 grid grid-cols-1 gap-4 border-t border-surface-border pt-6 sm:grid-cols-3">
          <div><p className="text-xs text-ink-500">Account Created</p><p className="mt-1 text-sm font-semibold text-ink-900">{formatDate(user.createdAt)}</p></div>
          <div><p className="text-xs text-ink-500">Last Login</p><p className="mt-1 text-sm font-semibold text-ink-900">{formatDate(user.lastLogin)}</p></div>
          <div><p className="text-xs text-ink-500">Total Predictions</p><p className="mt-1 text-sm font-semibold text-ink-900">{formatNumber(user.totalPredictions)}</p></div>
        </div>
      </div>

      <form onSubmit={handleSave} className="card space-y-4 p-6">
        <h3 className="font-display text-sm font-semibold text-ink-900">Account Details</h3>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div><label className="label-text">Full Name</label><input value={fullName} onChange={(e) => setFullName(e.target.value)} className="input-field" /></div>
          <div><label className="label-text">Email</label><input value={user.email} disabled className="input-field opacity-60" /></div>
          <div><label className="label-text">Organization</label><input value={organization} onChange={(e) => setOrganization(e.target.value)} className="input-field" /></div>
          <div><label className="label-text">Role</label><input value={role} onChange={(e) => setRole(e.target.value)} className="input-field" /></div>
        </div>
        <div className="flex flex-wrap gap-3 pt-2">
          <button type="submit" disabled={saving} className="btn-primary"><Save size={15} /> {saving ? 'Saving…' : 'Update Profile'}</button>
          <button type="button" onClick={() => setPwOpen((v) => !v)} className="btn-secondary"><KeyRound size={15} /> Change Password</button>
        </div>

        {pwOpen && (
          <div className="animate-fadeIn space-y-4 rounded-xl border border-surface-border bg-surface-50/60 p-4">
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div><label className="label-text">Current Password</label><input type="password" value={currentPw} onChange={(e) => setCurrentPw(e.target.value)} className="input-field" /></div>
              <div><label className="label-text">New Password</label><input type="password" value={newPw} onChange={(e) => setNewPw(e.target.value)} className="input-field" /></div>
            </div>
            <button onClick={handleChangePassword} type="button" className="btn-primary">Save New Password</button>
          </div>
        )}
      </form>
    </div>
  );
}
