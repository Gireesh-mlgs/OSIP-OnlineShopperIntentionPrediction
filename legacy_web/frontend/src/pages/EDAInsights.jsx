import React, { useEffect, useState } from 'react';
import { 
  PieChart as PieIcon, 
  BarChart3, 
  TrendingUp, 
  Sparkles, 
  Layers, 
  Info, 
  DollarSign, 
  Clock, 
  Calendar, 
  Users 
} from 'lucide-react';
import { 
  ResponsiveContainer, 
  PieChart, 
  Pie, 
  Cell, 
  Tooltip, 
  BarChart, 
  Bar, 
  XAxis, 
  YAxis, 
  CartesianGrid, 
  Legend 
} from 'recharts';
import { api } from '../services/api';

const PIE_COLORS = ['#334155', '#10b981'];

export default function EDAInsights() {
  const [eda, setEda] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    async function loadEDA() {
      try {
        setLoading(true);
        const data = await api.getEDA();
        setEda(data);
      } catch (err) {
        setError(err.message || 'Failed to load exploratory data analysis');
      } finally {
        setLoading(false);
      }
    }
    loadEDA();
  }, []);

  if (loading) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[60vh] space-y-4">
        <div className="w-12 h-12 rounded-full border-4 border-cyan-500/20 border-t-cyan-500 animate-spin" />
        <p className="text-sm text-slate-400 font-medium">Computing statistical distributions across 12,330 records...</p>
      </div>
    );
  }

  if (error || !eda) {
    return (
      <div className="p-8 glass-panel rounded-2xl border border-rose-500/30 text-center space-y-4">
        <p className="text-rose-400 font-semibold">Failed to load Exploratory Data Analysis</p>
        <p className="text-xs text-slate-400 font-mono">{error}</p>
      </div>
    );
  }

  const { explanations } = eda;

  return (
    <div className="space-y-8 pb-16">
      {/* Title & Introduction */}
      <div className="glass-panel rounded-2xl p-6 sm:p-8">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-cyan-500/10 border border-cyan-500/30 text-cyan-400 text-xs font-semibold uppercase tracking-wider mb-2">
          <BarChart3 className="w-3.5 h-3.5" />
          Empirical Data Discovery
        </div>
        <h2 className="text-2xl sm:text-3xl font-black text-white font-['Outfit']">
          Exploratory Data Analysis & Insights
        </h2>
        <p className="text-xs sm:text-sm text-slate-400 mt-1 max-w-3xl">
          Comprehensive exploration of shopper navigational patterns, engagement velocity, and conversion drivers grounded in empirical statistical analysis of the UCI dataset.
        </p>
      </div>

      {/* 8 EDA Cards Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* 1. Purchase Distribution */}
        <div className="glass-panel rounded-2xl p-6 flex flex-col justify-between space-y-4">
          <div>
            <div className="flex items-center justify-between border-b border-slate-800/80 pb-3 mb-4">
              <div>
                <h3 className="text-base font-bold text-white font-['Outfit']">1. Purchase Distribution (Target Class)</h3>
                <p className="text-xs text-slate-400">Total sessions vs Converted purchases</p>
              </div>
            </div>

            <div className="h-56 relative flex items-center justify-center">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={eda.purchaseDistribution}
                    dataKey="count"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    innerRadius={60}
                    outerRadius={80}
                    paddingAngle={4}
                  >
                    {eda.purchaseDistribution.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={PIE_COLORS[index % PIE_COLORS.length]} />
                    ))}
                  </Pie>
                  <Tooltip
                    content={({ active, payload }) => {
                      if (active && payload && payload.length) {
                        const data = payload[0].payload;
                        return (
                          <div className="bg-slate-900 border border-slate-700 p-2.5 rounded-lg text-xs shadow-xl">
                            <span className="font-semibold text-white">{data.name}: </span>
                            <span className="text-cyan-400 font-mono font-bold">{data.count.toLocaleString()}</span>
                            <span className="text-slate-400"> ({data.percentage}%)</span>
                          </div>
                        );
                      }
                      return null;
                    }}
                  />
                </PieChart>
              </ResponsiveContainer>

              <div className="absolute flex flex-col items-center justify-center pointer-events-none text-center">
                <span className="text-xl font-black text-emerald-400 font-['Outfit']">
                  {eda.summary.conversionRate}%
                </span>
                <span className="text-[9px] text-slate-400 font-bold uppercase tracking-wider">
                  Conversion
                </span>
              </div>
            </div>
          </div>

          <div className="p-3.5 rounded-xl bg-slate-900/70 border border-slate-800 text-xs text-slate-300 leading-relaxed">
            <span className="font-bold text-cyan-400 block mb-1">Analytical Insight:</span>
            {explanations?.purchaseDistribution}
          </div>
        </div>

        {/* 2. Page Value vs Purchase */}
        <div className="glass-panel rounded-2xl p-6 flex flex-col justify-between space-y-4">
          <div>
            <div className="flex items-center justify-between border-b border-slate-800/80 pb-3 mb-4">
              <div>
                <h3 className="text-base font-bold text-white font-['Outfit']">2. Page Value vs Purchase Conversion</h3>
                <p className="text-xs text-slate-400">Conversion rate across PageValue bins</p>
              </div>
            </div>

            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={eda.pageValues?.binned} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
                  <XAxis dataKey="range" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                  <YAxis unit="%" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                  <Tooltip
                    content={({ active, payload }) => {
                      if (active && payload && payload.length) {
                        const data = payload[0].payload;
                        return (
                          <div className="bg-slate-900 border border-slate-700 p-2.5 rounded-lg text-xs shadow-xl">
                            <p className="font-bold text-white mb-1">PageValue Range: {data.range}</p>
                            <p className="text-slate-300">Conversion Rate: <span className="font-mono text-emerald-400 font-bold">{data.conversionRate}%</span></p>
                            <p className="text-slate-400 text-[10px]">Purchases: {data.purchases} / {data.total}</p>
                          </div>
                        );
                      }
                      return null;
                    }}
                  />
                  <Bar dataKey="conversionRate" fill="#10b981" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="p-3.5 rounded-xl bg-slate-900/70 border border-slate-800 text-xs text-slate-300 leading-relaxed">
            <span className="font-bold text-cyan-400 block mb-1">Analytical Insight:</span>
            {explanations?.pageValues}
          </div>
        </div>

        {/* 3. Exit Rate vs Purchase */}
        <div className="glass-panel rounded-2xl p-6 flex flex-col justify-between space-y-4">
          <div>
            <div className="flex items-center justify-between border-b border-slate-800/80 pb-3 mb-4">
              <div>
                <h3 className="text-base font-bold text-white font-['Outfit']">3. Exit Rate vs Purchase Conversion</h3>
                <p className="text-xs text-slate-400">Conversion drops sharply as exit rates rise</p>
              </div>
            </div>

            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={eda.exitRates?.binned} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
                  <XAxis dataKey="range" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                  <YAxis unit="%" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                  <Tooltip
                    content={({ active, payload }) => {
                      if (active && payload && payload.length) {
                        const data = payload[0].payload;
                        return (
                          <div className="bg-slate-900 border border-slate-700 p-2.5 rounded-lg text-xs shadow-xl">
                            <p className="font-bold text-white mb-1">Exit Rate Range: {data.range}</p>
                            <p className="text-slate-300">Conversion Rate: <span className="font-mono text-cyan-400 font-bold">{data.conversionRate}%</span></p>
                          </div>
                        );
                      }
                      return null;
                    }}
                  />
                  <Bar dataKey="conversionRate" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="p-3.5 rounded-xl bg-slate-900/70 border border-slate-800 text-xs text-slate-300 leading-relaxed">
            <span className="font-bold text-cyan-400 block mb-1">Analytical Insight:</span>
            {explanations?.exitRates}
          </div>
        </div>

        {/* 4. Bounce Rate vs Purchase */}
        <div className="glass-panel rounded-2xl p-6 flex flex-col justify-between space-y-4">
          <div>
            <div className="flex items-center justify-between border-b border-slate-800/80 pb-3 mb-4">
              <div>
                <h3 className="text-base font-bold text-white font-['Outfit']">4. Bounce Rate vs Purchase Conversion</h3>
                <p className="text-xs text-slate-400">Buyers almost never bounce on initial landing</p>
              </div>
            </div>

            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={eda.bounceRates?.binned} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
                  <XAxis dataKey="range" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                  <YAxis unit="%" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                  <Tooltip
                    content={({ active, payload }) => {
                      if (active && payload && payload.length) {
                        const data = payload[0].payload;
                        return (
                          <div className="bg-slate-900 border border-slate-700 p-2.5 rounded-lg text-xs shadow-xl">
                            <p className="font-bold text-white mb-1">Bounce Rate Range: {data.range}</p>
                            <p className="text-slate-300">Conversion Rate: <span className="font-mono text-indigo-400 font-bold">{data.conversionRate}%</span></p>
                          </div>
                        );
                      }
                      return null;
                    }}
                  />
                  <Bar dataKey="conversionRate" fill="#818cf8" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="p-3.5 rounded-xl bg-slate-900/70 border border-slate-800 text-xs text-slate-300 leading-relaxed">
            <span className="font-bold text-cyan-400 block mb-1">Analytical Insight:</span>
            {explanations?.bounceRates}
          </div>
        </div>

        {/* 5. Product Related Duration vs Purchase */}
        <div className="glass-panel rounded-2xl p-6 flex flex-col justify-between space-y-4">
          <div>
            <div className="flex items-center justify-between border-b border-slate-800/80 pb-3 mb-4">
              <div>
                <h3 className="text-base font-bold text-white font-['Outfit']">5. Product Related Duration vs Purchase</h3>
                <p className="text-xs text-slate-400">Time spent browsing catalog items</p>
              </div>
            </div>

            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={eda.productDuration?.binned} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
                  <XAxis dataKey="range" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                  <YAxis unit="%" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                  <Tooltip
                    content={({ active, payload }) => {
                      if (active && payload && payload.length) {
                        const data = payload[0].payload;
                        return (
                          <div className="bg-slate-900 border border-slate-700 p-2.5 rounded-lg text-xs shadow-xl">
                            <p className="font-bold text-white mb-1">Product Duration: {data.range}</p>
                            <p className="text-slate-300">Conversion Rate: <span className="font-mono text-purple-400 font-bold">{data.conversionRate}%</span></p>
                          </div>
                        );
                      }
                      return null;
                    }}
                  />
                  <Bar dataKey="conversionRate" fill="#c084fc" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="p-3.5 rounded-xl bg-slate-900/70 border border-slate-800 text-xs text-slate-300 leading-relaxed">
            <span className="font-bold text-cyan-400 block mb-1">Analytical Insight:</span>
            {explanations?.productDuration}
          </div>
        </div>

        {/* 6. Visitor Type vs Purchase */}
        <div className="glass-panel rounded-2xl p-6 flex flex-col justify-between space-y-4">
          <div>
            <div className="flex items-center justify-between border-b border-slate-800/80 pb-3 mb-4">
              <div>
                <h3 className="text-base font-bold text-white font-['Outfit']">6. Visitor Type vs Purchase Conversion</h3>
                <p className="text-xs text-slate-400">Comparing Returning vs New Visitors</p>
              </div>
            </div>

            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={eda.visitorStats} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
                  <XAxis dataKey="visitorType" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                  <YAxis unit="%" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                  <Tooltip
                    content={({ active, payload }) => {
                      if (active && payload && payload.length) {
                        const data = payload[0].payload;
                        return (
                          <div className="bg-slate-900 border border-slate-700 p-2.5 rounded-lg text-xs shadow-xl">
                            <p className="font-bold text-white mb-1">{data.visitorType}</p>
                            <p className="text-slate-300">Conversion Rate: <span className="font-mono text-cyan-400 font-bold">{data.conversionRate}%</span></p>
                            <p className="text-slate-400 text-[10px]">Total Sessions: {data.totalSessions}</p>
                          </div>
                        );
                      }
                      return null;
                    }}
                  />
                  <Bar dataKey="conversionRate" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="p-3.5 rounded-xl bg-slate-900/70 border border-slate-800 text-xs text-slate-300 leading-relaxed">
            <span className="font-bold text-cyan-400 block mb-1">Analytical Insight:</span>
            {explanations?.visitorType}
          </div>
        </div>

        {/* 7. Month vs Purchase */}
        <div className="glass-panel rounded-2xl p-6 flex flex-col justify-between space-y-4">
          <div>
            <div className="flex items-center justify-between border-b border-slate-800/80 pb-3 mb-4">
              <div>
                <h3 className="text-base font-bold text-white font-['Outfit']">7. Month vs Purchase Conversion</h3>
                <p className="text-xs text-slate-400">Monthly seasonality and holiday campaigns</p>
              </div>
            </div>

            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={eda.monthStats} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
                  <XAxis dataKey="month" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                  <YAxis unit="%" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                  <Tooltip
                    content={({ active, payload }) => {
                      if (active && payload && payload.length) {
                        const data = payload[0].payload;
                        return (
                          <div className="bg-slate-900 border border-slate-700 p-2.5 rounded-lg text-xs shadow-xl">
                            <p className="font-bold text-white mb-1">{data.month}</p>
                            <p className="text-slate-300">Conversion Rate: <span className="font-mono text-indigo-400 font-bold">{data.conversionRate}%</span></p>
                          </div>
                        );
                      }
                      return null;
                    }}
                  />
                  <Bar dataKey="conversionRate" fill="#818cf8" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="p-3.5 rounded-xl bg-slate-900/70 border border-slate-800 text-xs text-slate-300 leading-relaxed">
            <span className="font-bold text-cyan-400 block mb-1">Analytical Insight:</span>
            {explanations?.month}
          </div>
        </div>

        {/* 8. Weekend vs Purchase */}
        <div className="glass-panel rounded-2xl p-6 flex flex-col justify-between space-y-4">
          <div>
            <div className="flex items-center justify-between border-b border-slate-800/80 pb-3 mb-4">
              <div>
                <h3 className="text-base font-bold text-white font-['Outfit']">8. Weekend vs Weekday Conversion</h3>
                <p className="text-xs text-slate-400">Impact of leisure browsing days on buying readiness</p>
              </div>
            </div>

            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={eda.weekendStats} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
                  <XAxis dataKey="weekend" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                  <YAxis unit="%" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                  <Tooltip
                    content={({ active, payload }) => {
                      if (active && payload && payload.length) {
                        const data = payload[0].payload;
                        return (
                          <div className="bg-slate-900 border border-slate-700 p-2.5 rounded-lg text-xs shadow-xl">
                            <p className="font-bold text-white mb-1">{data.weekend}</p>
                            <p className="text-slate-300">Conversion Rate: <span className="font-mono text-emerald-400 font-bold">{data.conversionRate}%</span></p>
                          </div>
                        );
                      }
                      return null;
                    }}
                  />
                  <Bar dataKey="conversionRate" fill="#10b981" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="p-3.5 rounded-xl bg-slate-900/70 border border-slate-800 text-xs text-slate-300 leading-relaxed">
            <span className="font-bold text-cyan-400 block mb-1">Analytical Insight:</span>
            {explanations?.weekend}
          </div>
        </div>
      </div>
    </div>
  );
}
