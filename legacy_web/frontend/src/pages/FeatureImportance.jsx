import React, { useEffect, useState } from 'react';
import { 
  Layers, 
  HelpCircle, 
  Info, 
  Sparkles, 
  CheckCircle2, 
  BarChart3, 
  Compass, 
  TrendingUp,
  Sliders,
  DollarSign
} from 'lucide-react';
import { 
  ResponsiveContainer, 
  BarChart, 
  Bar, 
  XAxis, 
  YAxis, 
  CartesianGrid, 
  Tooltip 
} from 'recharts';
import { api } from '../services/api';

const FEATURE_DEFINITIONS = [
  {
    name: 'PageValues',
    importanceRank: '#1',
    description: 'Average Page Value score assigned by Google Analytics for web pages visited by the user before completing an e-commerce transaction.',
    impact: 'High Positive Signal when > 0',
  },
  {
    name: 'ExitRates',
    importanceRank: '#2',
    description: 'The percentage of pageviews on the visited pages that were the final session view before the user exited the website.',
    impact: 'Negative Signal: Higher exit rates reduce purchase probability.',
  },
  {
    name: 'ProductRelated_Duration',
    importanceRank: '#3',
    description: 'Total cumulative time in seconds spent viewing product-related item pages and catalog listings.',
    impact: 'High Positive Signal: Deeper catalog exploration indicates high buying intent.',
  },
  {
    name: 'ProductRelated',
    importanceRank: '#4',
    description: 'The total count of distinct product pages viewed by the visitor in this single browsing session.',
    impact: 'Positive Signal: High product page view count signifies shopping activity.',
  },
  {
    name: 'BounceRates',
    importanceRank: '#5',
    description: 'The percentage of visitors who enter the site and leave ("bounce") rather than continuing to view other pages.',
    impact: 'Strong Negative Signal: High bounce rates indicate disengagement.',
  },
  {
    name: 'Administrative_Duration',
    importanceRank: '#6',
    description: 'Time spent in seconds navigating administrative pages (account management, settings, user profiles, policies).',
    impact: 'Moderate Signal: Users checking accounts or order status.',
  },
  {
    name: 'Month_Nov',
    importanceRank: '#7',
    description: 'Indicator variable for sessions occurring in November, capturing holiday shopping seasonality and Black Friday promotions.',
    impact: 'Seasonal Positive Spike: Highest conversion volume of the year.',
  },
];

export default function FeatureImportance() {
  const [importanceData, setImportanceData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [viewMode, setViewMode] = useState('individual'); // 'individual' or 'grouped'

  useEffect(() => {
    async function loadImportance() {
      try {
        setLoading(true);
        const res = await api.getFeatureImportance();
        setImportanceData(res);
      } catch (err) {
        setError(err.message || 'Failed to fetch feature importance');
      } finally {
        setLoading(false);
      }
    }
    loadImportance();
  }, []);

  if (loading) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[60vh] space-y-4">
        <div className="w-12 h-12 rounded-full border-4 border-cyan-500/20 border-t-cyan-500 animate-spin" />
        <p className="text-sm text-slate-400 font-medium">Extracting Mean Decrease Impurity (MDI) weights...</p>
      </div>
    );
  }

  if (error || !importanceData) {
    return (
      <div className="p-8 glass-panel rounded-2xl border border-rose-500/30 text-center space-y-4">
        <p className="text-rose-400 font-semibold">Failed to load feature importance rankings</p>
        <p className="text-xs text-slate-400 font-mono">{error}</p>
      </div>
    );
  }

  const rawFeatures = (importanceData.top_features || []).slice(0, 15);
  const groupedFeatures = importanceData.grouped_features || [];

  const chartSource = viewMode === 'individual' ? rawFeatures : groupedFeatures;
  const chartData = chartSource.map((f) => ({
    name: f.feature.replace(/_/g, ' '),
    importance: +(f.importance * 100).toFixed(2),
  })).reverse(); // Reverse so highest appears on top of horizontal bar

  return (
    <div className="space-y-8 pb-16">
      {/* Title & Introduction */}
      <div className="glass-panel rounded-2xl p-6 sm:p-8">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-cyan-500/10 border border-cyan-500/30 text-cyan-400 text-xs font-semibold uppercase tracking-wider mb-2">
          <Layers className="w-3.5 h-3.5" />
          Model Interpretability
        </div>
        <h2 className="text-2xl sm:text-3xl font-black text-white font-['Outfit']">
          Why does the model predict this?
        </h2>
        <p className="text-xs sm:text-sm text-slate-400 mt-1 max-w-3xl">
          Random Forest feature importance reveals the Gini impurity contribution of each browsing signal across 300 decision trees in our ensemble pipeline.
        </p>
      </div>

      {/* Main Chart Card */}
      <div className="glass-panel rounded-2xl p-6 space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-800/80 pb-4">
          <div>
            <h3 className="text-base font-bold text-white font-['Outfit']">
              Random Forest Gini Importance Rankings
            </h3>
            <p className="text-xs text-slate-400">
              Mean Decrease in Impurity (MDI) across 300 estimators
            </p>
          </div>

          {/* View Toggle */}
          <div className="flex items-center gap-1.5 p-1 bg-slate-900 rounded-xl border border-slate-800 self-start sm:self-auto">
            <button
              onClick={() => setViewMode('individual')}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-all cursor-pointer ${
                viewMode === 'individual'
                  ? 'bg-cyan-500 text-white shadow-md shadow-cyan-500/20'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Top 15 Features
            </button>
            <button
              onClick={() => setViewMode('grouped')}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-all cursor-pointer ${
                viewMode === 'grouped'
                  ? 'bg-cyan-500 text-white shadow-md shadow-cyan-500/20'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Grouped Categories
            </button>
          </div>
        </div>

        {/* Horizontal Bar Chart */}
        <div className="h-96 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              layout="vertical"
              data={chartData}
              margin={{ top: 10, right: 30, left: 110, bottom: 10 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
              <XAxis type="number" unit="%" tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <YAxis dataKey="name" type="category" tick={{ fill: '#cbd5e1', fontSize: 11 }} />
              <Tooltip
                content={({ active, payload }) => {
                  if (active && payload && payload.length) {
                    const d = payload[0].payload;
                    return (
                      <div className="bg-slate-900 border border-slate-700 p-2.5 rounded-xl text-xs shadow-2xl space-y-1">
                        <p className="font-bold text-white">{d.name}</p>
                        <p className="text-cyan-400 font-mono font-bold">Relative Importance: {d.importance}%</p>
                      </div>
                    );
                  }
                  return null;
                }}
              />
              <Bar dataKey="importance" fill="#10b981" radius={[0, 6, 6, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        {/* Scientific Disclaimer Alert */}
        <div className="p-4 rounded-xl bg-slate-900/90 border border-slate-800 text-xs text-slate-300 leading-relaxed flex items-start gap-3">
          <Info className="w-5 h-5 text-cyan-400 mt-0.5 shrink-0" />
          <div>
            <strong className="text-white block mb-0.5">Important Interpretability Note:</strong>
            {importanceData.explanation || 'Feature importance indicates how strongly each feature contributed to the Random Forest\'s overall decision-making. It does not imply causation.'}
          </div>
        </div>
      </div>

      {/* Feature Meaning Dictionary Grid */}
      <div className="space-y-4">
        <h3 className="text-base font-bold text-white font-['Outfit']">
          Domain Dictionary & Behavioral Impact
        </h3>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {FEATURE_DEFINITIONS.map((def, i) => (
            <div key={i} className="glass-panel rounded-2xl p-5 space-y-2.5 flex flex-col justify-between">
              <div>
                <div className="flex items-center justify-between">
                  <span className="text-sm font-bold text-white font-['Outfit']">{def.name}</span>
                  <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-cyan-500/10 text-cyan-400 border border-cyan-500/20 font-bold">
                    {def.importanceRank} Driver
                  </span>
                </div>
                <p className="text-xs text-slate-400 mt-1.5 leading-relaxed">
                  {def.description}
                </p>
              </div>

              <div className="p-2.5 rounded-xl bg-slate-900/70 border border-slate-800 text-[11px] font-medium text-emerald-400">
                {def.impact}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
