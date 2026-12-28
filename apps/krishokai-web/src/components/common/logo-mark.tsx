export function LogoMark({ compact = false }: { compact?: boolean }) {
  return (
    <div className="flex items-center gap-3">
      <div className="relative flex h-11 w-11 items-center justify-center overflow-hidden rounded-2xl border border-white/60 bg-[linear-gradient(145deg,rgba(19,78,54,0.98),rgba(74,222,128,0.78))] shadow-[0_14px_34px_rgba(34,197,94,0.28)]">
        <div className="absolute inset-0 bg-[radial-gradient(circle_at_30%_25%,rgba(255,255,255,0.35),transparent_45%)]" />
        <span className="relative text-lg font-semibold text-white">ক</span>
      </div>
      {!compact ? (
        <div className="space-y-0.5">
          <p className="text-sm font-medium uppercase tracking-[0.22em] text-emerald-800/70">
            KrishokAI
          </p>
          <p className="text-lg font-semibold text-emerald-950">
            Dialect-Aware Agricultural Copilot
          </p>
        </div>
      ) : null}
    </div>
  );
}
