import { ShieldCheck } from 'lucide-react';

export default function Logo({ collapsed = false }: { collapsed?: boolean }) {
  return (
    <div className="flex items-center gap-2.5">
      <div className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-gradient-to-br from-primary-500 to-primary-700 text-white shadow-soft">
        <ShieldCheck size={19} strokeWidth={2.25} />
      </div>
      {!collapsed && (
        <div className="leading-tight">
          <p className="font-display text-[15px] font-bold tracking-tight text-ink-900">ChurnPredict AI</p>
          <p className="text-[11px] font-medium text-ink-500">Customer Intelligence</p>
        </div>
      )}
    </div>
  );
}
