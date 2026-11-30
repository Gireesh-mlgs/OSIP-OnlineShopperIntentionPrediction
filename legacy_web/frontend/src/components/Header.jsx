import React from 'react';
import { Menu, Sparkles, Database, BarChart2, ShieldCheck } from 'lucide-react';

export default function Header({ currentTab, setTab, setIsMobileOpen, bestModel, bestRocAuc }) {
  const getTabTitle = () => {
    switch (currentTab) {
      case 'dashboard':
        return { title: 'Executive Analytics Dashboard', subtitle: 'Real-time overview of online shopper behavioral patterns and purchase conversion signals' };
      case 'predict':
        return { title: 'Purchase Intention Inference Engine', subtitle: 'Simulate browsing sessions and evaluate conversion probability across trained pipelines' };
      case 'models':
        return { title: 'Machine Learning Model Benchmarks', subtitle: 'Comparative evaluation across 5 algorithmic classifiers on stratified holdout test data' };
      case 'eda':
        return { title: 'Exploratory Data Analysis & Insights', subtitle: 'Data-grounded distributions, funnel behaviors, and statistical drivers of conversion' };
      case 'dataset':
        return { title: 'UCI Dataset Interactive Explorer', subtitle: 'Browse, filter, sort, and inspect 12,330 e-commerce sessions from the official UCI repository' };
      case 'importance':
        return { title: 'Model Interpretability & Feature Importance', subtitle: 'Understand how behavioral signals drive Random Forest decision-making' };
      case 'about':
        return { title: 'Project Overview & Academic Viva Guide', subtitle: 'Architecture, mathematical methodologies, metric explanations, and presentation talking points' };
      default:
        return { title: 'Online Shopper Purchase Prediction', subtitle: 'Predictive Analytics Platform' };
    }
  };

  const { title, subtitle } = getTabTitle();

  return (
    <header className="sticky top-0 z-30 bg-[#0b0f19]/80 backdrop-blur-xl border-b border-slate-800/80 px-6 py-4 flex items-center justify-between">
      <div className="flex items-center gap-4">
        {/* Mobile menu toggle */}
        <button
          onClick={() => setIsMobileOpen(true)}
          className="lg:hidden p-2 rounded-lg bg-slate-800 text-slate-300 hover:text-white"
          aria-label="Open sidebar menu"
        >
          <Menu className="w-5 h-5" />
        </button>

        <div>
          <h1 className="text-xl font-bold text-white font-['Outfit'] tracking-tight flex items-center gap-2">
            {title}
          </h1>
          <p className="text-xs text-slate-400 hidden sm:block">
            {subtitle}
          </p>
        </div>
      </div>

      {/* Quick Action Badges */}
      <div className="flex items-center gap-3">
        {bestModel && (
          <div className="hidden md:flex items-center gap-2 px-3 py-1.5 rounded-lg bg-emerald-500/10 border border-emerald-500/20 text-xs">
            <ShieldCheck className="w-4 h-4 text-emerald-400" />
            <span className="text-slate-400">Top Model:</span>
            <span className="font-semibold text-emerald-400">{bestModel}</span>
            <span className="text-slate-500 font-mono">({(bestRocAuc * 100).toFixed(1)}% AUC)</span>
          </div>
        )}

        {currentTab !== 'predict' && (
          <button
            onClick={() => setTab('predict')}
            className="flex items-center gap-2 px-3.5 py-1.5 rounded-lg bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-white text-xs font-semibold shadow-md shadow-cyan-500/20 transition-all cursor-pointer"
          >
            <Sparkles className="w-3.5 h-3.5" />
            <span>Test Prediction</span>
          </button>
        )}
      </div>
    </header>
  );
}
