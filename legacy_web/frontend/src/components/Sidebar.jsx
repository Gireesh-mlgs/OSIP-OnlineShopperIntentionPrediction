import React from 'react';
import { 
  LayoutDashboard, 
  Sparkles, 
  BarChart3, 
  PieChart, 
  Database, 
  Layers, 
  Info,
  Activity,
  CheckCircle2,
  AlertCircle
} from 'lucide-react';

const NAV_ITEMS = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard, tag: 'Overview' },
  { id: 'predict', label: 'Prediction', icon: Sparkles, tag: 'Live AI' },
  { id: 'models', label: 'Model Performance', icon: BarChart3, tag: '5 Models' },
  { id: 'eda', label: 'EDA & Insights', icon: PieChart, tag: 'Analytics' },
  { id: 'dataset', label: 'Dataset Explorer', icon: Database, tag: '12.3k Rows' },
  { id: 'importance', label: 'Feature Importance', icon: Layers, tag: 'Interpret' },
  { id: 'about', label: 'About Project', icon: Info, tag: 'Viva Guide' },
];

export default function Sidebar({ currentTab, setTab, apiHealth, isMobileOpen, setIsMobileOpen }) {
  return (
    <>
      {/* Mobile Backdrop */}
      {isMobileOpen && (
        <div 
          className="fixed inset-0 bg-black/60 z-40 lg:hidden backdrop-blur-sm"
          onClick={() => setIsMobileOpen(false)}
        />
      )}

      <aside className={`
        fixed top-0 bottom-0 left-0 z-50 w-72 bg-[#0d1322] border-r border-slate-800/80 flex flex-col justify-between
        transition-transform duration-300 ease-in-out lg:translate-x-0
        ${isMobileOpen ? 'translate-x-0' : '-translate-x-full'}
      `}>
        {/* Top Logo and Branding */}
        <div>
          <div className="p-6 border-b border-slate-800/60">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-cyan-500 to-indigo-600 flex items-center justify-center shadow-lg shadow-cyan-500/20 text-white font-black text-xl tracking-wider">
                OS
              </div>
              <div>
                <div className="flex items-center gap-1.5">
                  <span className="font-extrabold text-xl tracking-tight bg-gradient-to-r from-white via-slate-100 to-slate-400 bg-clip-text text-transparent font-['Outfit']">
                    OSPI
                  </span>
                  <span className="px-1.5 py-0.5 text-[10px] font-semibold bg-cyan-500/10 text-cyan-400 border border-cyan-500/20 rounded">
                    ML v1.0
                  </span>
                </div>
                <p className="text-[11px] text-slate-400 font-medium">
                  Shopper Purchase Intelligence
                </p>
              </div>
            </div>
          </div>

          {/* Navigation Items */}
          <nav className="p-4 space-y-1.5">
            <div className="px-3 py-2 text-[10px] font-bold uppercase tracking-wider text-slate-400">
              Core Navigation
            </div>
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive = currentTab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => {
                    setTab(item.id);
                    if (setIsMobileOpen) setIsMobileOpen(false);
                  }}
                  className={`
                    w-full flex items-center justify-between px-3.5 py-2.5 rounded-xl text-sm font-medium transition-all group relative
                    ${isActive 
                      ? 'bg-gradient-to-r from-cyan-500/15 to-indigo-500/10 text-cyan-400 border border-cyan-500/30 shadow-sm shadow-cyan-500/10' 
                      : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 border border-transparent'
                    }
                  `}
                >
                  <div className="flex items-center gap-3">
                    <Icon className={`w-4 h-4 transition-colors ${isActive ? 'text-cyan-400' : 'text-slate-400 group-hover:text-slate-300'}`} />
                    <span>{item.label}</span>
                  </div>
                  {item.tag && (
                    <span className={`text-[10px] px-2 py-0.5 rounded-full font-semibold transition-colors ${
                      isActive 
                        ? 'bg-cyan-500/20 text-cyan-300' 
                        : 'bg-slate-800 text-slate-400 group-hover:text-slate-300'
                    }`}>
                      {item.tag}
                    </span>
                  )}
                  {isActive && (
                    <div className="absolute left-0 top-1/2 -translate-y-1/2 w-1 h-6 bg-cyan-400 rounded-r-full" />
                  )}
                </button>
              );
            })}
          </nav>
        </div>

        {/* Bottom Platform Badges & Backend Status */}
        <div className="p-4 border-t border-slate-800/80 bg-[#090d18]/50 space-y-3">
          {/* Status Indicator */}
          <div className="flex items-center justify-between px-3 py-2 rounded-lg bg-slate-900/80 border border-slate-800 text-xs">
            <div className="flex items-center gap-2">
              <span className="relative flex h-2 w-2">
                <span className={`animate-ping absolute inline-flex h-full w-full rounded-full opacity-75 ${apiHealth ? 'bg-emerald-400' : 'bg-amber-400'}`}></span>
                <span className={`relative inline-flex rounded-full h-2 w-2 ${apiHealth ? 'bg-emerald-500' : 'bg-amber-500'}`}></span>
              </span>
              <span className="text-slate-300 font-medium">FastAPI Engine</span>
            </div>
            <span className={`text-[11px] font-mono font-medium ${apiHealth ? 'text-emerald-400' : 'text-amber-400'}`}>
              {apiHealth ? 'Connected' : 'Syncing'}
            </span>
          </div>

          {/* Badges */}
          <div className="grid grid-cols-3 gap-1.5 text-center">
            <div className="p-1.5 rounded-lg bg-slate-900/60 border border-slate-800/60">
              <div className="text-[10px] text-slate-400 font-medium">Dataset</div>
              <div className="text-[11px] font-bold text-slate-200">UCI 468</div>
            </div>
            <div className="p-1.5 rounded-lg bg-slate-900/60 border border-slate-800/60">
              <div className="text-[10px] text-slate-400 font-medium">Models</div>
              <div className="text-[11px] font-bold text-cyan-400">5 ML</div>
            </div>
            <div className="p-1.5 rounded-lg bg-slate-900/60 border border-slate-800/60">
              <div className="text-[10px] text-slate-400 font-medium">Pipeline</div>
              <div className="text-[11px] font-bold text-emerald-400">Trained</div>
            </div>
          </div>
        </div>
      </aside>
    </>
  );
}
