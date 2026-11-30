import React, { useEffect, useState } from 'react';
import { 
  Users, 
  ShoppingCart, 
  Percent, 
  Trophy, 
  TrendingUp, 
  ArrowRight, 
  Sparkles, 
  Database,
  BarChart3,
  Layers,
  CheckCircle2,
  Clock,
  ExternalLink
} from 'lucide-react';
import { 
  PieChart, 
  Pie, 
  Cell, 
  ResponsiveContainer, 
  Tooltip, 
  BarChart, 
  Bar, 
  XAxis, 
  YAxis, 
  CartesianGrid 
} from 'recharts';
import StatCard from '../components/StatCard';
import { api } from '../services/api';

const DONUT_COLORS = ['#334155', '#10b981'];

export default function Dashboard({ setTab }) {
  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    async function loadDashboardStats() {
      try {
        setLoading(true);
        const data = await api.getStats();
        setStats(data);
      } catch (err) {
        setError(err.message || 'Failed to load dashboard data');
      } finally {
        setLoading(false);
      }
    }
    loadDashboardStats();
  }, []);

  if (loading) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[60vh] space-y-4">
        <div className="w-12 h-12 rounded-full border-4 border-cyan-500/20 border-t-cyan-500 animate-spin" />
        <p className="text-sm text-slate-400 font-medium">Aggregating session metrics & model analytics...</p>
      </div>
    );
  }

  if (error || !stats) {
    return (
      <div className="p-8 glass-panel rounded-2xl border border-rose-500/30 text-center space-y-4">
        <p className="text-rose-400 font-semibold">Failed to connect to ML Backend</p>
        <p className="text-xs text-slate-400 font-mono">{error}</p>
        <button
          onClick={() => window.location.reload()}
          className="px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-white"
        >
          Retry Connection
        </button>
      </div>
    );
  }

  // Format Top Features for Horizontal Bar Chart
  const featureChartData = (stats.topFeatures || []).map((f) => ({
    name: f.feature.replace(/_/g, ' '),
    importance: +(f.importance * 100).toFixed(2),
  }));

  return (
    <div className="space-y-8 pb-12">
      {/* Hero Section */}
      <div className="relative overflow-hidden rounded-3xl bg-gradient-to-r from-slate-900 via-slate-900/90 to-indigo-950/80 border border-slate-800 p-8 sm:p-10 shadow-2xl">
        <div className="absolute top-0 right-0 -mt-8 -mr-8 w-96 h-96 bg-gradient-to-br from-cyan-500/10 via-indigo-500/10 to-transparent rounded-full blur-3xl pointer-events-none" />

        <div className="relative z-10 max-w-3xl space-y-4">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-cyan-500/10 border border-cyan-500/30 text-cyan-400 text-xs font-semibold uppercase tracking-wider">
            <Sparkles className="w-3.5 h-3.5" />
            Machine Learning Predictive Analytics
          </div>

          <h1 className="text-3xl sm:text-4xl lg:text-5xl font-extrabold text-white font-['Outfit'] tracking-tight leading-tight">
            ONLINE SHOPPER <br />
            <span className="bg-gradient-to-r from-cyan-400 via-teal-300 to-indigo-400 bg-clip-text text-transparent">
              PURCHASE INTENTION
            </span>
          </h1>

          <p className="text-sm sm:text-base text-slate-300 leading-relaxed max-w-2xl">
            Predict customer purchase intent before the customer leaves. Built on the <strong>UCI 12,330 Session Dataset</strong> with 5 trained ML pipelines, real-time feature engineering, and class imbalance handling.
          </p>

          {/* CTAs */}
          <div className="pt-2 flex flex-wrap items-center gap-4">
            <button
              onClick={() => setTab('predict')}
              className="px-6 py-3 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-white font-bold text-sm flex items-center gap-2 shadow-lg shadow-cyan-500/25 transition-all transform hover:-translate-y-0.5 cursor-pointer"
            >
              <span>Run Prediction</span>
              <ArrowRight className="w-4 h-4" />
            </button>

            <button
              onClick={() => setTab('dataset')}
              className="px-6 py-3 rounded-xl bg-slate-800/80 hover:bg-slate-700/80 text-slate-200 font-semibold text-sm border border-slate-700/60 flex items-center gap-2 transition-all cursor-pointer"
            >
              <Database className="w-4 h-4 text-cyan-400" />
              <span>Explore Dataset</span>
            </button>

            <button
              onClick={() => setTab('models')}
              className="px-6 py-3 rounded-xl bg-slate-800/40 hover:bg-slate-800 text-slate-300 font-semibold text-sm border border-slate-700/40 flex items-center gap-2 transition-all cursor-pointer"
            >
              <BarChart3 className="w-4 h-4 text-indigo-400" />
              <span>Model Benchmarks</span>
            </button>
          </div>
        </div>
      </div>

      {/* KPI Cards Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
        <StatCard
          title="Total Sessions"
          value={stats.totalSessions.toLocaleString()}
          subtitle="UCI 468 Dataset records"
          icon={Users}
          color="indigo"
        />
        <StatCard
          title="Purchase Sessions"
          value={stats.purchaseSessions.toLocaleString()}
          subtitle="Converted shoppers (1)"
          icon={ShoppingCart}
          color="emerald"
          trend="Target Class"
        />
        <StatCard
          title="Conversion Rate"
          value={`${stats.conversionRate}%`}
          subtitle="Class imbalance ratio"
          icon={Percent}
          color="purple"
          trend="15.5% / 84.5%"
        />
        <StatCard
          title="Best Model"
          value={stats.bestModel}
          subtitle="Evaluated on 20% test"
          icon={Trophy}
          color="amber"
          trend="Top Precision/Recall"
        />
        <StatCard
          title="Best ROC-AUC"
          value={(stats.bestRocAuc * 100).toFixed(2) + '%'}
          subtitle="Hold-out discriminative score"
          icon={TrendingUp}
          color="cyan"
          trend="Excellent"
        />
      </div>

      {/* Primary Analytics Charts Row */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Donut Chart: Purchase Distribution */}
        <div className="glass-panel rounded-2xl p-6 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-4">
              <div>
                <h2 className="text-base font-bold text-white font-['Outfit']">Purchase Distribution</h2>
                <p className="text-xs text-slate-400">Class imbalance in target variable (Revenue)</p>
              </div>
              <span className="text-[10px] font-bold px-2 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700">
                12,330 Total
              </span>
            </div>

            <div className="h-56 relative flex items-center justify-center">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={stats.purchaseDistribution}
                    dataKey="count"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    innerRadius={62}
                    outerRadius={85}
                    paddingAngle={4}
                  >
                    {stats.purchaseDistribution.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={DONUT_COLORS[index % DONUT_COLORS.length]} />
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

              {/* Center Donut Label */}
              <div className="absolute flex flex-col items-center justify-center pointer-events-none text-center">
                <span className="text-2xl font-black text-emerald-400 font-['Outfit']">
                  {stats.conversionRate}%
                </span>
                <span className="text-[10px] text-slate-400 font-semibold uppercase tracking-wider">
                  Conversion
                </span>
              </div>
            </div>
          </div>

          <div className="pt-4 border-t border-slate-800/80 flex items-center justify-around text-xs">
            <div className="flex items-center gap-2">
              <div className="w-3 h-3 rounded-full bg-slate-700" />
              <span className="text-slate-400">No Purchase: <strong className="text-slate-200">84.5%</strong></span>
            </div>
            <div className="flex items-center gap-2">
              <div className="w-3 h-3 rounded-full bg-emerald-500" />
              <span className="text-slate-400">Purchase: <strong className="text-emerald-400">{stats.conversionRate}%</strong></span>
            </div>
          </div>
        </div>

        {/* Purchase Rate by Visitor Type */}
        <div className="glass-panel rounded-2xl p-6 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-4">
              <div>
                <h2 className="text-base font-bold text-white font-['Outfit']">Purchase Rate by Visitor Type</h2>
                <p className="text-xs text-slate-400">Conversion efficiency across user loyalty segments</p>
              </div>
            </div>

            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={stats.visitorStats} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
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
                            <p className="text-slate-400 text-[10px]">Purchases: {data.purchaseSessions} / {data.totalSessions} sessions</p>
                          </div>
                        );
                      }
                      return null;
                    }}
                  />
                  <Bar dataKey="conversionRate" fill="#38bdf8" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <p className="pt-3 border-t border-slate-800/80 text-[11px] text-slate-400">
            <strong>Key takeaway:</strong> New visitors often have explicit high-intent query arrival, giving higher immediate conversion rates.
          </p>
        </div>

        {/* Purchase Rate by Month */}
        <div className="glass-panel rounded-2xl p-6 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-4">
              <div>
                <h2 className="text-base font-bold text-white font-['Outfit']">Purchase Rate by Month</h2>
                <p className="text-xs text-slate-400">Seasonal spikes and holiday promotional trends</p>
              </div>
            </div>

            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={stats.monthStats} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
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
                            <p className="text-slate-400 text-[10px]">Sessions: {data.totalSessions}</p>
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

          <p className="pt-3 border-t border-slate-800/80 text-[11px] text-slate-400">
            <strong>November peak:</strong> Major surges correspond to Black Friday & Cyber Week promotions.
          </p>
        </div>
      </div>

      {/* Feature Importance Quick Bar & Project Highlights */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Horizontal Bar Chart for Random Forest Features */}
        <div className="lg:col-span-2 glass-panel rounded-2xl p-6">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-base font-bold text-white font-['Outfit']">Top Decision Drivers (Random Forest)</h2>
              <p className="text-xs text-slate-400">Relative importance score of key session signals</p>
            </div>
            <button
              onClick={() => setTab('importance')}
              className="text-xs font-semibold text-cyan-400 hover:text-cyan-300 flex items-center gap-1 cursor-pointer"
            >
              <span>View All Features</span>
              <ExternalLink className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                layout="vertical"
                data={featureChartData}
                margin={{ top: 5, right: 20, left: 70, bottom: 5 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
                <XAxis type="number" unit="%" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <YAxis dataKey="name" type="category" tick={{ fill: '#cbd5e1', fontSize: 11 }} />
                <Tooltip
                  content={({ active, payload }) => {
                    if (active && payload && payload.length) {
                      const data = payload[0].payload;
                      return (
                        <div className="bg-slate-900 border border-slate-700 p-2 rounded-lg text-xs shadow-xl">
                          <p className="font-bold text-white">{data.name}</p>
                          <p className="text-cyan-400 font-mono font-bold">Contribution: {data.importance}%</p>
                        </div>
                      );
                    }
                    return null;
                  }}
                />
                <Bar dataKey="importance" fill="#10b981" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Predictive Flow Summary Card */}
        <div className="glass-panel rounded-2xl p-6 flex flex-col justify-between space-y-4">
          <div>
            <h2 className="text-base font-bold text-white font-['Outfit'] mb-1">ML Pipeline Architecture</h2>
            <p className="text-xs text-slate-400 mb-4">Complete production-ready pipeline</p>

            <div className="space-y-2.5">
              <div className="flex items-start gap-2.5 text-xs p-2.5 rounded-xl bg-slate-900/60 border border-slate-800">
                <CheckCircle2 className="w-4 h-4 text-emerald-400 mt-0.5 shrink-0" />
                <div>
                  <strong className="text-slate-200">Domain Feature Engineering</strong>
                  <p className="text-slate-400 text-[11px]">Computes AvgTimePerPage, ProductShares, ExitBounceGap</p>
                </div>
              </div>

              <div className="flex items-start gap-2.5 text-xs p-2.5 rounded-xl bg-slate-900/60 border border-slate-800">
                <CheckCircle2 className="w-4 h-4 text-cyan-400 mt-0.5 shrink-0" />
                <div>
                  <strong className="text-slate-200">ColumnTransformer Pipeline</strong>
                  <p className="text-slate-400 text-[11px]">Median imputation + StandardScaler + OneHotEncoder</p>
                </div>
              </div>

              <div className="flex items-start gap-2.5 text-xs p-2.5 rounded-xl bg-slate-900/60 border border-slate-800">
                <CheckCircle2 className="w-4 h-4 text-indigo-400 mt-0.5 shrink-0" />
                <div>
                  <strong className="text-slate-200">Imbalance-Aware Loss</strong>
                  <p className="text-slate-400 text-[11px]">Balanced class weights for robust recall on positive buyers</p>
                </div>
              </div>
            </div>
          </div>

          <button
            onClick={() => setTab('predict')}
            className="w-full py-2.5 rounded-xl bg-gradient-to-r from-cyan-500/20 to-indigo-500/20 hover:from-cyan-500/30 hover:to-indigo-500/30 border border-cyan-500/30 text-cyan-300 text-xs font-bold flex items-center justify-center gap-2 transition-all cursor-pointer"
          >
            <Sparkles className="w-3.5 h-3.5" />
            <span>Launch Live Prediction Form</span>
          </button>
        </div>
      </div>
    </div>
  );
}
