import React, { useState, useMemo } from 'react';
import { 
  Sparkles, 
  RotateCcw, 
  Layers, 
  TrendingUp, 
  TrendingDown, 
  HelpCircle, 
  Sliders, 
  Compass, 
  Monitor, 
  Clock, 
  FileText, 
  Percent, 
  DollarSign, 
  Calendar, 
  CheckCircle, 
  XCircle,
  AlertTriangle,
  Zap,
  Info
} from 'lucide-react';
import { api } from '../services/api';

// Demo Presets for 1-click viva testing
const PRESETS = [
  {
    name: 'High-Intent Buyer (Ready to Purchase)',
    data: {
      Administrative: 3,
      Administrative_Duration: 85.0,
      Informational: 1,
      Informational_Duration: 30.0,
      ProductRelated: 24,
      ProductRelated_Duration: 1250.0,
      BounceRates: 0.002,
      ExitRates: 0.015,
      PageValues: 28.5,
      SpecialDay: 0.0,
      Month: 'Nov',
      OperatingSystems: 2,
      Browser: 2,
      Region: 1,
      TrafficType: 2,
      VisitorType: 'Returning_Visitor',
      Weekend: true,
      model: 'random_forest',
    },
  },
  {
    name: 'Casual Window Browser (Low Intent)',
    data: {
      Administrative: 0,
      Administrative_Duration: 0.0,
      Informational: 0,
      Informational_Duration: 0.0,
      ProductRelated: 3,
      ProductRelated_Duration: 35.0,
      BounceRates: 0.08,
      ExitRates: 0.12,
      PageValues: 0.0,
      SpecialDay: 0.0,
      Month: 'May',
      OperatingSystems: 1,
      Browser: 1,
      Region: 3,
      TrafficType: 3,
      VisitorType: 'Returning_Visitor',
      Weekend: false,
      model: 'random_forest',
    },
  },
  {
    name: 'High-Engagement Cart Abandoner (Moderate Intent)',
    data: {
      Administrative: 2,
      Administrative_Duration: 40.0,
      Informational: 0,
      Informational_Duration: 0.0,
      ProductRelated: 15,
      ProductRelated_Duration: 520.0,
      BounceRates: 0.01,
      ExitRates: 0.045,
      PageValues: 4.2,
      SpecialDay: 0.2,
      Month: 'Dec',
      OperatingSystems: 2,
      Browser: 2,
      Region: 2,
      TrafficType: 2,
      VisitorType: 'Returning_Visitor',
      Weekend: true,
      model: 'random_forest',
    },
  },
  {
    name: 'New Promotional Campaign Visitor',
    data: {
      Administrative: 1,
      Administrative_Duration: 25.0,
      Informational: 1,
      Informational_Duration: 15.0,
      ProductRelated: 12,
      ProductRelated_Duration: 640.0,
      BounceRates: 0.005,
      ExitRates: 0.02,
      PageValues: 18.0,
      SpecialDay: 0.0,
      Month: 'Oct',
      OperatingSystems: 3,
      Browser: 2,
      Region: 4,
      TrafficType: 1,
      VisitorType: 'New_Visitor',
      Weekend: false,
      model: 'random_forest',
    },
  },
];

const INITIAL_STATE = PRESETS[0].data;

const MODEL_OPTIONS = [
  { id: 'random_forest', name: 'Random Forest (Recommended)', tag: 'Best AUC' },
  { id: 'svm', name: 'Support Vector Machine (SVC)', tag: 'RBF Kernel' },
  { id: 'logistic_regression', name: 'Logistic Regression', tag: 'Linear' },
  { id: 'decision_tree', name: 'Decision Tree', tag: 'Interpretable' },
  { id: 'knn', name: 'k-Nearest Neighbors (k=15)', tag: 'Distance-based' },
];

const MONTHS = ['Feb', 'Mar', 'May', 'June', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const VISITOR_TYPES = [
  { value: 'Returning_Visitor', label: 'Returning Visitor' },
  { value: 'New_Visitor', label: 'New Visitor' },
  { value: 'Other', label: 'Other' },
];

export default function PredictionPage() {
  const [formData, setFormData] = useState(INITIAL_STATE);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  // Real-time client feature engineering for instantaneous feedback
  const clientEngineered = useMemo(() => {
    const totalPages = (Number(formData.Administrative) || 0) + (Number(formData.Informational) || 0) + (Number(formData.ProductRelated) || 0);
    const totalDuration = (Number(formData.Administrative_Duration) || 0) + (Number(formData.Informational_Duration) || 0) + (Number(formData.ProductRelated_Duration) || 0);
    const avgTimePerPage = totalPages > 0 ? (totalDuration / totalPages).toFixed(1) : 0;
    const productPageShare = totalPages > 0 ? (((Number(formData.ProductRelated) || 0) / totalPages) * 100).toFixed(1) : 0;
    const productDurationShare = totalDuration > 0 ? (((Number(formData.ProductRelated_Duration) || 0) / totalDuration) * 100).toFixed(1) : 0;
    const exitBounceGap = ((Number(formData.ExitRates) || 0) - (Number(formData.BounceRates) || 0)).toFixed(4);

    return {
      totalPages,
      totalDuration: totalDuration.toFixed(1),
      avgTimePerPage,
      productPageShare,
      productDurationShare,
      exitBounceGap,
    };
  }, [formData]);

  const handleInputChange = (field, value) => {
    setFormData((prev) => ({
      ...prev,
      [field]: value,
    }));
  };

  const loadPreset = (presetData) => {
    setFormData(presetData);
    setResult(null);
    setError(null);
  };

  const handleReset = () => {
    setFormData(INITIAL_STATE);
    setResult(null);
    setError(null);
  };

  const handlePredict = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);

    try {
      const payload = {
        Administrative: Number(formData.Administrative),
        Administrative_Duration: Number(formData.Administrative_Duration),
        Informational: Number(formData.Informational),
        Informational_Duration: Number(formData.Informational_Duration),
        ProductRelated: Number(formData.ProductRelated),
        ProductRelated_Duration: Number(formData.ProductRelated_Duration),
        BounceRates: Number(formData.BounceRates),
        ExitRates: Number(formData.ExitRates),
        PageValues: Number(formData.PageValues),
        SpecialDay: Number(formData.SpecialDay),
        Month: formData.Month,
        OperatingSystems: Number(formData.OperatingSystems),
        Browser: Number(formData.Browser),
        Region: Number(formData.Region),
        TrafficType: Number(formData.TrafficType),
        VisitorType: formData.VisitorType,
        Weekend: Boolean(formData.Weekend),
        model: formData.model,
      };

      const res = await api.predict(payload);
      setResult(res);
    } catch (err) {
      setError(err.message || 'Error occurred while computing prediction');
    } finally {
      setLoading(false);
    }
  };

  // SVG Gauge calculations
  const radius = 70;
  const circumference = 2 * Math.PI * radius;
  const progress = result ? (result.risk_score / 100) * circumference : 0;
  const strokeDashoffset = circumference - progress;

  const getRiskColor = (cat) => {
    switch (cat) {
      case 'Very High':
        return { stroke: '#10b981', text: 'text-emerald-400', bg: 'bg-emerald-500/10', border: 'border-emerald-500/30' };
      case 'High':
        return { stroke: '#06b6d4', text: 'text-cyan-400', bg: 'bg-cyan-500/10', border: 'border-cyan-500/30' };
      case 'Medium':
        return { stroke: '#f59e0b', text: 'text-amber-400', bg: 'bg-amber-500/10', border: 'border-amber-500/30' };
      case 'Low':
      default:
        return { stroke: '#ef4444', text: 'text-rose-400', bg: 'bg-rose-500/10', border: 'border-rose-500/30' };
    }
  };

  const riskColors = result ? getRiskColor(result.risk_category) : null;

  return (
    <div className="space-y-8 pb-16">
      {/* Header & Preset Selector Bar */}
      <div className="glass-panel rounded-2xl p-6 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 text-xs text-cyan-400 font-bold uppercase tracking-wider mb-1">
            <Sparkles className="w-3.5 h-3.5" />
            <span>Interactive Machine Learning Inference</span>
          </div>
          <h2 className="text-2xl font-black text-white font-['Outfit']">Predict Purchase Intention</h2>
          <p className="text-xs text-slate-400">
            Enter browsing-session parameters below to estimate purchase probability through trained pipeline models.
          </p>
        </div>

        {/* Viva Presets Selector */}
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-semibold text-slate-400">Viva Presets:</span>
          {PRESETS.map((p, idx) => (
            <button
              key={idx}
              type="button"
              onClick={() => loadPreset(p.data)}
              className="px-2.5 py-1.5 rounded-lg bg-slate-800/90 hover:bg-slate-700 text-slate-200 text-xs font-medium border border-slate-700 transition-colors cursor-pointer"
            >
              {p.name.split(' (')[0]}
            </button>
          ))}
        </div>
      </div>

      <form onSubmit={handlePredict} className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left 7 Cols: Input Form Sections */}
        <div className="lg:col-span-7 space-y-6">
          {/* Algorithm Selector */}
          <div className="glass-panel rounded-2xl p-5 space-y-3">
            <div className="flex items-center justify-between">
              <label className="text-xs font-bold text-slate-300 uppercase tracking-wider flex items-center gap-2">
                <Sliders className="w-3.5 h-3.5 text-cyan-400" />
                Select Machine Learning Model
              </label>
              <span className="text-[11px] text-slate-400">5 Pipelines Available</span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              {MODEL_OPTIONS.map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => handleInputChange('model', m.id)}
                  className={`p-3 rounded-xl text-left border transition-all flex items-center justify-between cursor-pointer ${
                    formData.model === m.id
                      ? 'bg-cyan-500/15 border-cyan-500/50 text-white shadow-sm shadow-cyan-500/20'
                      : 'bg-slate-900/60 border-slate-800 text-slate-300 hover:border-slate-700'
                  }`}
                >
                  <div>
                    <div className="text-xs font-bold">{m.name}</div>
                    <div className="text-[10px] text-slate-400">{m.tag}</div>
                  </div>
                  {formData.model === m.id && (
                    <div className="w-2 h-2 rounded-full bg-cyan-400" />
                  )}
                </button>
              ))}
            </div>
          </div>

          {/* Group 1: Browsing Activity */}
          <div className="glass-panel rounded-2xl p-6 space-y-4">
            <div className="border-b border-slate-800/80 pb-3 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <FileText className="w-4 h-4 text-cyan-400" />
                <h3 className="text-sm font-bold text-white uppercase tracking-wider font-['Outfit']">
                  1. Browsing Activity
                </h3>
              </div>
              <span className="text-[11px] text-slate-400">Pages visited & duration</span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
              {/* Admin */}
              <div className="space-y-1.5 p-3 rounded-xl bg-slate-900/50 border border-slate-800/80">
                <label className="text-xs font-semibold text-slate-300">Administrative Pages</label>
                <input
                  type="number"
                  min="0"
                  value={formData.Administrative}
                  onChange={(e) => handleInputChange('Administrative', e.target.value)}
                  className="w-full bg-slate-800/80 border border-slate-700 rounded-lg px-3 py-1.5 text-sm text-white font-mono focus:outline-none focus:border-cyan-400"
                  required
                />
                <label className="text-[11px] text-slate-400 block pt-1">Duration (seconds)</label>
                <input
                  type="number"
                  step="0.1"
                  min="0"
                  value={formData.Administrative_Duration}
                  onChange={(e) => handleInputChange('Administrative_Duration', e.target.value)}
                  className="w-full bg-slate-800/80 border border-slate-700 rounded-lg px-3 py-1.5 text-sm text-white font-mono focus:outline-none focus:border-cyan-400"
                  required
                />
              </div>

              {/* Informational */}
              <div className="space-y-1.5 p-3 rounded-xl bg-slate-900/50 border border-slate-800/80">
                <label className="text-xs font-semibold text-slate-300">Informational Pages</label>
                <input
                  type="number"
                  min="0"
                  value={formData.Informational}
                  onChange={(e) => handleInputChange('Informational', e.target.value)}
                  className="w-full bg-slate-800/80 border border-slate-700 rounded-lg px-3 py-1.5 text-sm text-white font-mono focus:outline-none focus:border-cyan-400"
                  required
                />
                <label className="text-[11px] text-slate-400 block pt-1">Duration (seconds)</label>
                <input
                  type="number"
                  step="0.1"
                  min="0"
                  value={formData.Informational_Duration}
                  onChange={(e) => handleInputChange('Informational_Duration', e.target.value)}
                  className="w-full bg-slate-800/80 border border-slate-700 rounded-lg px-3 py-1.5 text-sm text-white font-mono focus:outline-none focus:border-cyan-400"
                  required
                />
              </div>

              {/* Product Related */}
              <div className="space-y-1.5 p-3 rounded-xl bg-cyan-950/20 border border-cyan-500/20">
                <label className="text-xs font-semibold text-cyan-300">Product Pages (Key)</label>
                <input
                  type="number"
                  min="0"
                  value={formData.ProductRelated}
                  onChange={(e) => handleInputChange('ProductRelated', e.target.value)}
                  className="w-full bg-slate-800/80 border border-cyan-500/40 rounded-lg px-3 py-1.5 text-sm text-white font-mono focus:outline-none focus:border-cyan-400"
                  required
                />
                <label className="text-[11px] text-cyan-300/80 block pt-1">Duration (seconds)</label>
                <input
                  type="number"
                  step="0.1"
                  min="0"
                  value={formData.ProductRelated_Duration}
                  onChange={(e) => handleInputChange('ProductRelated_Duration', e.target.value)}
                  className="w-full bg-slate-800/80 border border-cyan-500/40 rounded-lg px-3 py-1.5 text-sm text-white font-mono focus:outline-none focus:border-cyan-400"
                  required
                />
              </div>
            </div>
          </div>

          {/* Group 2: Session Behavior */}
          <div className="glass-panel rounded-2xl p-6 space-y-4">
            <div className="border-b border-slate-800/80 pb-3 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Compass className="w-4 h-4 text-indigo-400" />
                <h3 className="text-sm font-bold text-white uppercase tracking-wider font-['Outfit']">
                  2. Session Behavior
                </h3>
              </div>
              <span className="text-[11px] text-slate-400">Engagement & Funnel Value</span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              {/* Page Values (Crucial Driver) */}
              <div className="p-3.5 rounded-xl bg-emerald-950/20 border border-emerald-500/30 space-y-1.5 sm:col-span-2">
                <div className="flex items-center justify-between">
                  <label className="text-xs font-bold text-emerald-400 flex items-center gap-1.5">
                    <DollarSign className="w-3.5 h-3.5" />
                    Page Value Score (Highest Importance Feature)
                  </label>
                  <span className="font-mono text-emerald-300 font-bold text-sm">
                    {formData.PageValues}
                  </span>
                </div>
                <input
                  type="number"
                  step="0.1"
                  min="0"
                  max="300"
                  value={formData.PageValues}
                  onChange={(e) => handleInputChange('PageValues', e.target.value)}
                  className="w-full bg-slate-800/90 border border-emerald-500/40 rounded-lg px-3 py-2 text-sm text-white font-mono focus:outline-none focus:border-emerald-400"
                  required
                />
                <p className="text-[11px] text-slate-400">
                  Calculated by Google Analytics based on pages visited before e-commerce transactions. 0.0 = no high-intent conversion pages visited.
                </p>
              </div>

              {/* Bounce Rate */}
              <div className="space-y-1.5 p-3 rounded-xl bg-slate-900/50 border border-slate-800">
                <div className="flex items-center justify-between">
                  <label className="text-xs font-semibold text-slate-300">Bounce Rate</label>
                  <span className="font-mono text-cyan-400 text-xs">{(formData.BounceRates * 100).toFixed(1)}%</span>
                </div>
                <input
                  type="number"
                  step="0.001"
                  min="0"
                  max="0.20"
                  value={formData.BounceRates}
                  onChange={(e) => handleInputChange('BounceRates', e.target.value)}
                  className="w-full bg-slate-800/80 border border-slate-700 rounded-lg px-3 py-1.5 text-sm text-white font-mono focus:outline-none focus:border-cyan-400"
                  required
                />
                <input
                  type="range"
                  min="0"
                  max="0.20"
                  step="0.001"
                  value={formData.BounceRates}
                  onChange={(e) => handleInputChange('BounceRates', e.target.value)}
                  className="w-full accent-cyan-400 cursor-pointer"
                />
              </div>

              {/* Exit Rate */}
              <div className="space-y-1.5 p-3 rounded-xl bg-slate-900/50 border border-slate-800">
                <div className="flex items-center justify-between">
                  <label className="text-xs font-semibold text-slate-300">Exit Rate</label>
                  <span className="font-mono text-cyan-400 text-xs">{(formData.ExitRates * 100).toFixed(1)}%</span>
                </div>
                <input
                  type="number"
                  step="0.001"
                  min="0"
                  max="0.20"
                  value={formData.ExitRates}
                  onChange={(e) => handleInputChange('ExitRates', e.target.value)}
                  className="w-full bg-slate-800/80 border border-slate-700 rounded-lg px-3 py-1.5 text-sm text-white font-mono focus:outline-none focus:border-cyan-400"
                  required
                />
                <input
                  type="range"
                  min="0"
                  max="0.20"
                  step="0.001"
                  value={formData.ExitRates}
                  onChange={(e) => handleInputChange('ExitRates', e.target.value)}
                  className="w-full accent-indigo-400 cursor-pointer"
                />
              </div>

              {/* Special Day */}
              <div className="space-y-1.5 p-3 rounded-xl bg-slate-900/50 border border-slate-800 sm:col-span-2">
                <div className="flex items-center justify-between">
                  <label className="text-xs font-semibold text-slate-300">Special Day Closeness (0.0 = Normal, 1.0 = Holiday/Mother's Day)</label>
                  <span className="font-mono text-slate-300 text-xs">{formData.SpecialDay}</span>
                </div>
                <input
                  type="number"
                  step="0.1"
                  min="0"
                  max="1.0"
                  value={formData.SpecialDay}
                  onChange={(e) => handleInputChange('SpecialDay', e.target.value)}
                  className="w-full bg-slate-800/80 border border-slate-700 rounded-lg px-3 py-1.5 text-sm text-white font-mono focus:outline-none focus:border-cyan-400"
                  required
                />
              </div>
            </div>
          </div>

          {/* Group 3: User Context */}
          <div className="glass-panel rounded-2xl p-6 space-y-4">
            <div className="border-b border-slate-800/80 pb-3 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Monitor className="w-4 h-4 text-purple-400" />
                <h3 className="text-sm font-bold text-white uppercase tracking-wider font-['Outfit']">
                  3. User Context & Environment
                </h3>
              </div>
              <span className="text-[11px] text-slate-400">Demographic & Technical Attributes</span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
              {/* Month */}
              <div className="space-y-1.5">
                <label className="text-xs font-semibold text-slate-300">Month</label>
                <select
                  value={formData.Month}
                  onChange={(e) => handleInputChange('Month', e.target.value)}
                  className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-cyan-400 cursor-pointer"
                >
                  {MONTHS.map((m) => (
                    <option key={m} value={m}>{m}</option>
                  ))}
                </select>
              </div>

              {/* Visitor Type */}
              <div className="space-y-1.5">
                <label className="text-xs font-semibold text-slate-300">Visitor Type</label>
                <select
                  value={formData.VisitorType}
                  onChange={(e) => handleInputChange('VisitorType', e.target.value)}
                  className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-cyan-400 cursor-pointer"
                >
                  {VISITOR_TYPES.map((v) => (
                    <option key={v.value} value={v.value}>{v.label}</option>
                  ))}
                </select>
              </div>

              {/* Operating System */}
              <div className="space-y-1.5">
                <label className="text-xs font-semibold text-slate-300">Operating System (1-8)</label>
                <input
                  type="number"
                  min="1"
                  max="8"
                  value={formData.OperatingSystems}
                  onChange={(e) => handleInputChange('OperatingSystems', e.target.value)}
                  className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white font-mono focus:outline-none focus:border-cyan-400"
                  required
                />
              </div>

              {/* Browser */}
              <div className="space-y-1.5">
                <label className="text-xs font-semibold text-slate-300">Browser ID (1-13)</label>
                <input
                  type="number"
                  min="1"
                  max="13"
                  value={formData.Browser}
                  onChange={(e) => handleInputChange('Browser', e.target.value)}
                  className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white font-mono focus:outline-none focus:border-cyan-400"
                  required
                />
              </div>

              {/* Region */}
              <div className="space-y-1.5">
                <label className="text-xs font-semibold text-slate-300">Region ID (1-9)</label>
                <input
                  type="number"
                  min="1"
                  max="9"
                  value={formData.Region}
                  onChange={(e) => handleInputChange('Region', e.target.value)}
                  className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white font-mono focus:outline-none focus:border-cyan-400"
                  required
                />
              </div>

              {/* Traffic Type */}
              <div className="space-y-1.5">
                <label className="text-xs font-semibold text-slate-300">Traffic Type (1-20)</label>
                <input
                  type="number"
                  min="1"
                  max="20"
                  value={formData.TrafficType}
                  onChange={(e) => handleInputChange('TrafficType', e.target.value)}
                  className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white font-mono focus:outline-none focus:border-cyan-400"
                  required
                />
              </div>

              {/* Weekend Toggle */}
              <div className="sm:col-span-3 pt-2">
                <label className="flex items-center gap-3 cursor-pointer p-3 rounded-xl bg-slate-900/50 border border-slate-800 hover:border-slate-700">
                  <input
                    type="checkbox"
                    checked={formData.Weekend}
                    onChange={(e) => handleInputChange('Weekend', e.target.checked)}
                    className="w-4 h-4 rounded text-cyan-500 focus:ring-cyan-400 focus:ring-offset-slate-900 accent-cyan-500"
                  />
                  <div>
                    <span className="text-xs font-bold text-white">Weekend Session</span>
                    <p className="text-[11px] text-slate-400">Check if this browsing session occurred on Saturday or Sunday</p>
                  </div>
                </label>
              </div>
            </div>
          </div>

          {/* Action Buttons */}
          <div className="flex items-center gap-4">
            <button
              type="submit"
              disabled={loading}
              className="flex-1 py-3.5 px-6 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-white font-bold text-sm flex items-center justify-center gap-2 shadow-lg shadow-cyan-500/25 transition-all transform hover:-translate-y-0.5 cursor-pointer disabled:opacity-50"
            >
              {loading ? (
                <>
                  <div className="w-4 h-4 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                  <span>Computing Inference Pipeline...</span>
                </>
              ) : (
                <>
                  <Sparkles className="w-4 h-4" />
                  <span>Predict Purchase Intention</span>
                </>
              )}
            </button>

            <button
              type="button"
              onClick={handleReset}
              className="p-3.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700 transition-colors cursor-pointer"
              title="Reset Form"
            >
              <RotateCcw className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Right 5 Cols: Real-time Feature Engineering & Prediction Result */}
        <div className="lg:col-span-5 space-y-6">
          {/* Real-time Feature Engineering Preview Card */}
          <div className="glass-panel rounded-2xl p-5 space-y-3">
            <div className="flex items-center justify-between border-b border-slate-800/80 pb-2.5">
              <div className="flex items-center gap-2">
                <Zap className="w-4 h-4 text-amber-400" />
                <h4 className="text-xs font-bold text-white uppercase tracking-wider font-['Outfit']">
                  Feature Engineering Preview
                </h4>
              </div>
              <span className="text-[10px] font-mono bg-slate-800 text-slate-300 px-2 py-0.5 rounded border border-slate-700">
                Calculated in Pipeline
              </span>
            </div>

            <div className="grid grid-cols-2 gap-2 text-xs">
              <div className="p-2.5 rounded-lg bg-slate-900/60 border border-slate-800/60">
                <span className="text-[10px] text-slate-400 block">Total Pages:</span>
                <span className="text-sm font-bold text-white font-mono">{clientEngineered.totalPages}</span>
              </div>

              <div className="p-2.5 rounded-lg bg-slate-900/60 border border-slate-800/60">
                <span className="text-[10px] text-slate-400 block">Total Duration:</span>
                <span className="text-sm font-bold text-white font-mono">{clientEngineered.totalDuration}s</span>
              </div>

              <div className="p-2.5 rounded-lg bg-slate-900/60 border border-slate-800/60">
                <span className="text-[10px] text-slate-400 block">Avg Time / Page:</span>
                <span className="text-sm font-bold text-cyan-400 font-mono">{clientEngineered.avgTimePerPage}s</span>
              </div>

              <div className="p-2.5 rounded-lg bg-slate-900/60 border border-slate-800/60">
                <span className="text-[10px] text-slate-400 block">Product Page Share:</span>
                <span className="text-sm font-bold text-emerald-400 font-mono">{clientEngineered.productPageShare}%</span>
              </div>

              <div className="p-2.5 rounded-lg bg-slate-900/60 border border-slate-800/60">
                <span className="text-[10px] text-slate-400 block">Product Duration Share:</span>
                <span className="text-sm font-bold text-indigo-400 font-mono">{clientEngineered.productDurationShare}%</span>
              </div>

              <div className="p-2.5 rounded-lg bg-slate-900/60 border border-slate-800/60">
                <span className="text-[10px] text-slate-400 block">Exit - Bounce Spread:</span>
                <span className="text-sm font-bold text-purple-400 font-mono">{clientEngineered.exitBounceGap}</span>
              </div>
            </div>
          </div>

          {/* Prediction Result Card */}
          {result ? (
            <div className={`glass-panel rounded-2xl p-6 space-y-6 border-2 relative overflow-hidden ${
              result.prediction === 1 
                ? 'border-emerald-500/50 shadow-2xl shadow-emerald-500/10' 
                : 'border-rose-500/40 shadow-2xl shadow-rose-500/10'
            }`}>
              {/* Top Banner */}
              <div className="flex items-center justify-between">
                <div>
                  <span className="text-[10px] font-bold text-slate-400 uppercase tracking-wider block">
                    Prediction Result
                  </span>
                  <span className="text-xs text-slate-300 font-medium">Model: <strong>{result.model}</strong></span>
                </div>
                <div className={`px-3 py-1 rounded-full text-xs font-black uppercase tracking-wider flex items-center gap-1.5 ${
                  result.prediction === 1 
                    ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30' 
                    : 'bg-rose-500/20 text-rose-300 border border-rose-500/30'
                }`}>
                  {result.prediction === 1 ? <CheckCircle className="w-3.5 h-3.5" /> : <XCircle className="w-3.5 h-3.5" />}
                  {result.prediction_label}
                </div>
              </div>

              {/* Circular Gauge Visualization */}
              <div className="flex flex-col items-center justify-center py-2">
                <div className="relative w-44 h-44 flex items-center justify-center">
                  <svg className="w-full h-full transform -rotate-90">
                    {/* Background Track */}
                    <circle
                      cx="88"
                      cy="88"
                      r={radius}
                      stroke="#1e293b"
                      strokeWidth="12"
                      fill="transparent"
                    />
                    {/* Active Progress */}
                    <circle
                      cx="88"
                      cy="88"
                      r={radius}
                      stroke={riskColors.stroke}
                      strokeWidth="12"
                      fill="transparent"
                      strokeDasharray={circumference}
                      strokeDashoffset={strokeDashoffset}
                      strokeLinecap="round"
                      className="transition-all duration-1000 ease-out"
                    />
                  </svg>

                  {/* Inner text */}
                  <div className="absolute flex flex-col items-center justify-center text-center">
                    <span className="text-3xl font-black text-white font-['Outfit'] tracking-tight">
                      {result.risk_score}%
                    </span>
                    <span className={`text-xs font-bold uppercase tracking-wider ${riskColors.text}`}>
                      {result.risk_category} Intent
                    </span>
                  </div>
                </div>
              </div>

              {/* Summary Badges Grid */}
              <div className="grid grid-cols-2 gap-2 text-xs">
                <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
                  <span className="text-slate-400 block text-[11px]">Purchase Probability</span>
                  <span className="text-base font-bold text-white font-mono">{(result.probability * 100).toFixed(1)}%</span>
                </div>
                <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
                  <span className="text-slate-400 block text-[11px]">Intent Score</span>
                  <span className={`text-base font-bold font-mono ${riskColors.text}`}>{result.risk_score} / 100</span>
                </div>
              </div>

              {/* Summary Description */}
              <div className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800 text-xs text-slate-300 leading-relaxed">
                {result.intent_summary}
              </div>

              {/* Key Contributing Factors */}
              {result.key_factors && result.key_factors.length > 0 && (
                <div className="space-y-2">
                  <span className="text-xs font-bold text-slate-400 uppercase tracking-wider">
                    Key Influencing Factors:
                  </span>
                  <div className="space-y-1.5">
                    {result.key_factors.map((factor, i) => (
                      <div key={i} className="flex items-start gap-2 text-xs p-2 rounded-lg bg-slate-900/80 border border-slate-800/80">
                        {factor.impact === 'positive' ? (
                          <TrendingUp className="w-3.5 h-3.5 text-emerald-400 mt-0.5 shrink-0" />
                        ) : (
                          <TrendingDown className="w-3.5 h-3.5 text-rose-400 mt-0.5 shrink-0" />
                        )}
                        <div>
                          <strong className={factor.impact === 'positive' ? 'text-emerald-300' : 'text-rose-300'}>
                            {factor.factor}:
                          </strong>
                          <span className="text-slate-300 ml-1">{factor.detail}</span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="glass-panel rounded-2xl p-8 text-center space-y-4 border border-dashed border-slate-800">
              <div className="w-14 h-14 mx-auto rounded-full bg-cyan-500/10 border border-cyan-500/20 flex items-center justify-center text-cyan-400">
                <Sparkles className="w-7 h-7" />
              </div>
              <div className="space-y-1">
                <h4 className="text-base font-bold text-white font-['Outfit']">Ready for Inference</h4>
                <p className="text-xs text-slate-400 max-w-sm mx-auto">
                  Select a viva preset above or customize session values, then click <strong>"Predict Purchase Intention"</strong> to evaluate conversion probability.
                </p>
              </div>
            </div>
          )}

          {/* Error notice */}
          {error && (
            <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300 text-xs flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0 text-rose-400" />
              <span>{error}</span>
            </div>
          )}
        </div>
      </form>
    </div>
  );
}
