import React, { useEffect, useState } from 'react';
import { 
  Trophy, 
  BarChart3, 
  CheckCircle2, 
  AlertCircle, 
  Info, 
  Layers, 
  TrendingUp, 
  Cpu, 
  ShieldCheck 
} from 'lucide-react';
import { 
  BarChart, 
  Bar, 
  XAxis, 
  YAxis, 
  CartesianGrid, 
  Tooltip, 
  Legend, 
  ResponsiveContainer 
} from 'recharts';
import { api } from '../services/api';

export default function ModelPerformance() {
  const [modelData, setModelData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [selectedModelKey, setSelectedModelKey] = useState('random_forest');

  useEffect(() => {
    async function loadModels() {
      try {
        setLoading(true);
        const data = await api.getModels();
        setModelData(data);
        if (data && data.best_model) {
          setSelectedModelKey(data.best_model);
        }
      } catch (err) {
        setError(err.message || 'Failed to load model metrics');
      } finally {
        setLoading(false);
      }
    }
    loadModels();
  }, []);

  if (loading) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[60vh] space-y-4">
        <div className="w-12 h-12 rounded-full border-4 border-cyan-500/20 border-t-cyan-500 animate-spin" />
        <p className="text-sm text-slate-400 font-medium">Loading evaluation benchmarks across 5 algorithms...</p>
      </div>
    );
  }

  if (error || !modelData || !modelData.models) {
    return (
      <div className="p-8 glass-panel rounded-2xl border border-rose-500/30 text-center space-y-4">
        <p className="text-rose-400 font-semibold">Failed to fetch model evaluation metrics</p>
        <p className="text-xs text-slate-400 font-mono">{error}</p>
      </div>
    );
  }

  const modelsList = Object.values(modelData.models);

  // Grouped Bar Chart Data
  const chartData = modelsList.map((m) => ({
    name: m.name.replace('Support Vector Machine', 'SVM').replace('k-Nearest Neighbors', 'k-NN'),
    Accuracy: +(m.accuracy * 100).toFixed(1),
    Precision: +(m.precision * 100).toFixed(1),
    Recall: +(m.recall * 100).toFixed(1),
    F1: +(m.f1 * 100).toFixed(1),
    'ROC-AUC': +(m.roc_auc * 100).toFixed(1),
    key: m.key,
  }));

  const activeModelDetails = modelData.models[selectedModelKey] || modelsList[0];
  const cm = activeModelDetails?.confusion_matrix || [[0, 0], [0, 0]];
  const [tn, fp] = cm[0] || [0, 0];
  const [fn, tp] = cm[1] || [0, 0];
  const totalEvaluated = tn + fp + fn + tp;

  return (
    <div className="space-y-8 pb-16">
      {/* Top Title Banner */}
      <div className="glass-panel rounded-2xl p-6 sm:p-8 flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-cyan-500/10 border border-cyan-500/30 text-cyan-400 text-xs font-semibold uppercase tracking-wider mb-2">
            <Trophy className="w-3.5 h-3.5" />
            Rigorous Benchmark Evaluation
          </div>
          <h2 className="text-2xl sm:text-3xl font-black text-white font-['Outfit']">
            Model Performance Comparison
          </h2>
          <p className="text-xs sm:text-sm text-slate-400 mt-1 max-w-2xl">
            Comparing 5 classification pipelines trained on the UCI Dataset and evaluated on a Stratified 20% holdout test set ({activeModelDetails.test_samples.toLocaleString()} sessions).
          </p>
        </div>

        {/* Best Model Highlight Box */}
        <div className="p-4 rounded-2xl bg-gradient-to-br from-emerald-500/15 via-slate-900 to-indigo-950 border border-emerald-500/30 text-left sm:text-right shrink-0">
          <div className="text-[10px] font-bold text-emerald-400 uppercase tracking-wider flex items-center gap-1 sm:justify-end">
            <ShieldCheck className="w-3.5 h-3.5" />
            Top Ranked Classifier
          </div>
          <div className="text-xl font-black text-white font-['Outfit'] mt-0.5">
            {modelData.best_model_name}
          </div>
          <div className="text-xs text-slate-300 font-mono mt-1">
            ROC-AUC: <span className="text-emerald-400 font-bold">{(modelData.best_roc_auc * 100).toFixed(2)}%</span> | F1: <span className="text-cyan-400 font-bold">{(modelData.models[modelData.best_model]?.f1 * 100).toFixed(2)}%</span>
          </div>
        </div>
      </div>

      {/* Comparison Table */}
      <div className="glass-panel rounded-2xl overflow-hidden">
        <div className="p-6 border-b border-slate-800/80 flex items-center justify-between">
          <div>
            <h3 className="text-base font-bold text-white font-['Outfit']">Algorithm Benchmark Matrix</h3>
            <p className="text-xs text-slate-400">Values dynamically evaluated by Scikit-Learn test set inference</p>
          </div>
          <span className="text-xs px-2.5 py-1 rounded bg-slate-800 text-slate-300 border border-slate-700 font-mono">
            Stratified 80/20 Split
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="bg-slate-900/80 text-xs uppercase font-bold text-slate-400 border-b border-slate-800">
              <tr>
                <th className="px-6 py-3.5">Model Algorithm</th>
                <th className="px-6 py-3.5">Accuracy</th>
                <th className="px-6 py-3.5">Precision</th>
                <th className="px-6 py-3.5">Recall</th>
                <th className="px-6 py-3.5">F1-Score</th>
                <th className="px-6 py-3.5">ROC-AUC</th>
                <th className="px-6 py-3.5 text-center">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {modelsList.map((m) => {
                const isBest = m.key === modelData.best_model;
                const isSelected = m.key === selectedModelKey;
                return (
                  <tr
                    key={m.key}
                    onClick={() => setSelectedModelKey(m.key)}
                    className={`transition-colors cursor-pointer ${
                      isSelected 
                        ? 'bg-cyan-500/10' 
                        : isBest 
                          ? 'bg-emerald-500/5 hover:bg-slate-800/40' 
                          : 'hover:bg-slate-800/30'
                    }`}
                  >
                    <td className="px-6 py-4 font-semibold text-white flex items-center gap-2.5">
                      <div className={`w-2.5 h-2.5 rounded-full ${isBest ? 'bg-emerald-400' : 'bg-slate-600'}`} />
                      <span>{m.name}</span>
                    </td>
                    <td className="px-6 py-4 font-mono text-slate-200">
                      {(m.accuracy * 100).toFixed(2)}%
                    </td>
                    <td className="px-6 py-4 font-mono text-slate-200">
                      {(m.precision * 100).toFixed(2)}%
                    </td>
                    <td className="px-6 py-4 font-mono text-slate-200">
                      {(m.recall * 100).toFixed(2)}%
                    </td>
                    <td className="px-6 py-4 font-mono font-bold text-cyan-400">
                      {(m.f1 * 100).toFixed(2)}%
                    </td>
                    <td className="px-6 py-4 font-mono font-bold text-emerald-400">
                      {(m.roc_auc * 100).toFixed(2)}%
                    </td>
                    <td className="px-6 py-4 text-center">
                      {isBest ? (
                        <span className="px-2.5 py-1 rounded-full text-[10px] font-bold bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
                          ★ Best Model
                        </span>
                      ) : (
                        <span className="px-2 py-0.5 rounded text-[10px] text-slate-400 bg-slate-800 border border-slate-700">
                          Trained
                        </span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Grouped Bar Chart of Performance Metrics */}
      <div className="glass-panel rounded-2xl p-6">
        <div className="flex items-center justify-between mb-6">
          <div>
            <h3 className="text-base font-bold text-white font-['Outfit']">Comparative Metric Visualizer</h3>
            <p className="text-xs text-slate-400">Side-by-side comparison across all 5 evaluation metrics</p>
          </div>
        </div>

        <div className="h-80 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 20, right: 30, left: -10, bottom: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
              <XAxis dataKey="name" tick={{ fill: '#cbd5e1', fontSize: 12 }} />
              <YAxis unit="%" domain={[0, 100]} tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <Tooltip
                content={({ active, payload, label }) => {
                  if (active && payload && payload.length) {
                    return (
                      <div className="bg-slate-900 border border-slate-700 p-3 rounded-xl text-xs shadow-2xl space-y-1">
                        <p className="font-bold text-white mb-1.5 border-b border-slate-800 pb-1">{label}</p>
                        {payload.map((item, i) => (
                          <div key={i} className="flex items-center justify-between gap-4">
                            <span className="text-slate-400">{item.name}:</span>
                            <span className="font-mono font-bold" style={{ color: item.color }}>{item.value}%</span>
                          </div>
                        ))}
                      </div>
                    );
                  }
                  return null;
                }}
              />
              <Legend wrapperStyle={{ paddingTop: 10, fontSize: 12 }} />
              <Bar dataKey="Accuracy" fill="#64748b" radius={[4, 4, 0, 0]} />
              <Bar dataKey="Precision" fill="#38bdf8" radius={[4, 4, 0, 0]} />
              <Bar dataKey="Recall" fill="#818cf8" radius={[4, 4, 0, 0]} />
              <Bar dataKey="F1" fill="#c084fc" radius={[4, 4, 0, 0]} />
              <Bar dataKey="ROC-AUC" fill="#10b981" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Deep-Dive Grid: Confusion Matrix & Class Imbalance Discussion */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Confusion Matrix Interactive Deep-Dive */}
        <div className="lg:col-span-5 glass-panel rounded-2xl p-6 space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800/80 pb-3">
            <div>
              <h3 className="text-sm font-bold text-white uppercase tracking-wider font-['Outfit']">
                Confusion Matrix: {activeModelDetails.name}
              </h3>
              <p className="text-[11px] text-slate-400">Click any table row above to inspect specific classifier results</p>
            </div>
            <span className="text-[11px] font-mono text-cyan-400 bg-cyan-500/10 px-2 py-0.5 rounded border border-cyan-500/20">
              N = {totalEvaluated}
            </span>
          </div>

          {/* 2x2 Matrix Heatmap */}
          <div className="grid grid-cols-2 gap-3 pt-2">
            {/* True Negative */}
            <div className="p-4 rounded-xl bg-slate-900/90 border border-slate-800 text-center space-y-1">
              <span className="text-[10px] font-bold text-slate-400 uppercase tracking-wider block">
                True Negatives (TN)
              </span>
              <div className="text-2xl font-black text-slate-200 font-mono">
                {tn.toLocaleString()}
              </div>
              <p className="text-[10px] text-slate-400">Correct: No Purchase</p>
            </div>

            {/* False Positive */}
            <div className="p-4 rounded-xl bg-rose-950/20 border border-rose-500/30 text-center space-y-1">
              <span className="text-[10px] font-bold text-rose-400 uppercase tracking-wider block">
                False Positives (FP)
              </span>
              <div className="text-2xl font-black text-rose-300 font-mono">
                {fp.toLocaleString()}
              </div>
              <p className="text-[10px] text-rose-400/80">Type I Error (False Alarm)</p>
            </div>

            {/* False Negative */}
            <div className="p-4 rounded-xl bg-amber-950/20 border border-amber-500/30 text-center space-y-1">
              <span className="text-[10px] font-bold text-amber-400 uppercase tracking-wider block">
                False Negatives (FN)
              </span>
              <div className="text-2xl font-black text-amber-300 font-mono">
                {fn.toLocaleString()}
              </div>
              <p className="text-[10px] text-amber-400/80">Type II Error (Missed Buyer)</p>
            </div>

            {/* True Positive */}
            <div className="p-4 rounded-xl bg-emerald-950/20 border border-emerald-500/30 text-center space-y-1">
              <span className="text-[10px] font-bold text-emerald-400 uppercase tracking-wider block">
                True Positives (TP)
              </span>
              <div className="text-2xl font-black text-emerald-300 font-mono">
                {tp.toLocaleString()}
              </div>
              <p className="text-[10px] text-emerald-400/80">Correct: Purchase Detected</p>
            </div>
          </div>

          <div className="p-3 rounded-xl bg-slate-900/60 border border-slate-800 text-xs text-slate-300 leading-relaxed">
            <strong>Sensitivity (Recall):</strong> {( (tp / (tp + fn || 1)) * 100 ).toFixed(1)}% of all actual purchasing sessions were successfully identified by {activeModelDetails.name}.
          </div>
        </div>

        {/* Class Imbalance & Evaluation Metrics Educational Panel */}
        <div className="lg:col-span-7 glass-panel rounded-2xl p-6 space-y-4 flex flex-col justify-between">
          <div>
            <div className="flex items-center gap-2 text-cyan-400 mb-2">
              <Info className="w-4 h-4" />
              <h3 className="text-sm font-bold text-white uppercase tracking-wider font-['Outfit']">
                Why Accuracy is Deceptive (Class Imbalance in E-commerce)
              </h3>
            </div>

            <div className="space-y-3 text-xs text-slate-300 leading-relaxed">
              <p>
                In the Online Shoppers dataset, only <strong>15.5%</strong> of visits result in a transaction, while <strong>84.5%</strong> do not. A trivial baseline classifier predicting <em>"No Purchase"</em> 100% of the time achieves an automatic <strong>84.5% accuracy</strong>, yet fails completely in a commercial setting because it identifies 0 buyers (0% Recall).
              </p>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 pt-2">
                <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
                  <strong className="text-cyan-400 block mb-1">ROC-AUC</strong>
                  <p className="text-slate-400 text-[11px]">Measures ability to rank buyers higher than non-buyers across all classification thresholds.</p>
                </div>

                <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
                  <strong className="text-indigo-400 block mb-1">Recall</strong>
                  <p className="text-slate-400 text-[11px]">Minimizes false negatives to ensure high-intent buyers are not missed by marketing funnels.</p>
                </div>

                <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
                  <strong className="text-purple-400 block mb-1">F1-Score</strong>
                  <p className="text-slate-400 text-[11px]">Harmonic mean of precision and recall, balancing false alarms against missed conversions.</p>
                </div>
              </div>
            </div>
          </div>

          <div className="p-3.5 rounded-xl bg-indigo-500/10 border border-indigo-500/20 text-xs text-indigo-300 flex items-center gap-2">
            <CheckCircle2 className="w-4 h-4 text-indigo-400 shrink-0" />
            <span>
              All compatible models were trained with <code className="text-indigo-200 font-mono">class_weight="balanced"</code> to automatically penalize minority-class misclassifications.
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
