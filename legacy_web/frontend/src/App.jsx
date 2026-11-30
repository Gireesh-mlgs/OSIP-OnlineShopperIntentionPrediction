import React, { useState, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import Sidebar from './components/Sidebar';
import Header from './components/Header';
import Dashboard from './pages/Dashboard';
import PredictionPage from './pages/PredictionPage';
import ModelPerformance from './pages/ModelPerformance';
import EDAInsights from './pages/EDAInsights';
import DatasetExplorer from './pages/DatasetExplorer';
import FeatureImportance from './pages/FeatureImportance';
import AboutProject from './pages/AboutProject';
import { api } from './services/api';

export default function App() {
  const [currentTab, setCurrentTab] = useState('dashboard');
  const [apiHealth, setApiHealth] = useState(false);
  const [bestModel, setBestModel] = useState('Random Forest');
  const [bestRocAuc, setBestRocAuc] = useState(0.9179);
  const [isMobileOpen, setIsMobileOpen] = useState(false);

  // Check API health on load
  useEffect(() => {
    async function checkHealth() {
      try {
        const res = await api.getHealth();
        if (res.status === 'healthy') {
          setApiHealth(true);
        }
        const stats = await api.getStats();
        if (stats.bestModel) {
          setBestModel(stats.bestModel);
        }
        if (stats.bestRocAuc) {
          setBestRocAuc(stats.bestRocAuc);
        }
      } catch (err) {
        console.warn('API health check pending:', err);
        setApiHealth(false);
      }
    }

    checkHealth();
    const interval = setInterval(checkHealth, 15000);
    return () => clearInterval(interval);
  }, []);

  const renderContent = () => {
    switch (currentTab) {
      case 'dashboard':
        return <Dashboard setTab={setCurrentTab} />;
      case 'predict':
        return <PredictionPage />;
      case 'models':
        return <ModelPerformance />;
      case 'eda':
        return <EDAInsights />;
      case 'dataset':
        return <DatasetExplorer />;
      case 'importance':
        return <FeatureImportance />;
      case 'about':
        return <AboutProject />;
      default:
        return <Dashboard setTab={setCurrentTab} />;
    }
  };

  return (
    <div className="min-h-screen bg-[#0b0f19] text-slate-100 flex flex-col lg:flex-row bg-mesh-glow selection:bg-cyan-500 selection:text-white">
      {/* Sidebar */}
      <Sidebar
        currentTab={currentTab}
        setTab={setCurrentTab}
        apiHealth={apiHealth}
        isMobileOpen={isMobileOpen}
        setIsMobileOpen={setIsMobileOpen}
      />

      {/* Main Content Area */}
      <div className="flex-1 lg:pl-72 flex flex-col min-h-screen">
        {/* Dynamic Top Header */}
        <Header
          currentTab={currentTab}
          setTab={setCurrentTab}
          setIsMobileOpen={setIsMobileOpen}
          bestModel={bestModel}
          bestRocAuc={bestRocAuc}
        />

        {/* Page Container with Framer Motion Transition */}
        <main className="flex-1 px-4 sm:px-8 py-6 max-w-7xl w-full mx-auto">
          <AnimatePresence mode="wait">
            <motion.div
              key={currentTab}
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              transition={{ duration: 0.22, ease: 'easeOut' }}
            >
              {renderContent()}
            </motion.div>
          </AnimatePresence>
        </main>

        {/* Global Footer */}
        <footer className="border-t border-slate-800/60 px-6 py-4 text-center text-xs text-slate-500">
          <div className="flex flex-col sm:flex-row items-center justify-between gap-2 max-w-7xl mx-auto">
            <span>
              Online Shopper Purchase Intention Intelligence &copy; 2026
            </span>
            <div className="flex items-center gap-4 text-slate-400">
              <span>UCI Machine Learning 468</span>
              <span>•</span>
              <span>FastAPI Engine</span>
              <span>•</span>
              <span>5 Trained ML Pipelines</span>
            </div>
          </div>
        </footer>
      </div>
    </div>
  );
}
