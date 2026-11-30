import React from 'react';
import { 
  Info, 
  Target, 
  Database, 
  Cpu, 
  BarChart3, 
  Code, 
  CheckCircle2, 
  ShieldCheck, 
  Zap,
  ArrowRight,
  BookOpen
} from 'lucide-react';

export default function AboutProject() {
  return (
    <div className="space-y-8 pb-16">
      {/* Hero Header */}
      <div className="glass-panel rounded-2xl p-6 sm:p-8">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-cyan-500/10 border border-cyan-500/30 text-cyan-400 text-xs font-semibold uppercase tracking-wider mb-2">
          <BookOpen className="w-3.5 h-3.5" />
          Academic & Technical Documentation
        </div>
        <h2 className="text-2xl sm:text-3xl font-black text-white font-['Outfit']">
          Online Shopper Purchase Intention Intelligence
        </h2>
        <p className="text-xs sm:text-sm text-slate-400 mt-1 max-w-3xl">
          Comprehensive project report, architectural pipeline overview, algorithmic methodologies, and presentation talking points for college project demonstrations.
        </p>
      </div>

      {/* Problem Statement & Objective */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="glass-panel rounded-2xl p-6 space-y-3">
          <div className="flex items-center gap-2 text-indigo-400">
            <Info className="w-4 h-4" />
            <h3 className="text-base font-bold text-white font-['Outfit']">Problem Statement</h3>
          </div>
          <p className="text-xs sm:text-sm text-slate-300 leading-relaxed">
            E-commerce businesses receive immense volumes of web traffic, but only a fraction (~15%) convert into paying customers. Traditional analytics track past behavior in hindsight. Predicting whether an active session will result in a purchase allows e-commerce platforms to dynamically trigger tailored promotions, offer real-time checkout assistance, and minimize abandonment before the customer exits.
          </p>
        </div>

        <div className="glass-panel rounded-2xl p-6 space-y-3">
          <div className="flex items-center gap-2 text-cyan-400">
            <Target className="w-4 h-4" />
            <h3 className="text-base font-bold text-white font-['Outfit']">Project Objective</h3>
          </div>
          <p className="text-xs sm:text-sm text-slate-300 leading-relaxed">
            Design, train, and deploy an end-to-end Machine Learning classification platform that consumes session features (page views, durations, bounce rates, exit rates, PageValues, visitor history) and outputs instantaneous purchase probability with interpretability insights and high discriminative ROC-AUC score.
          </p>
        </div>
      </div>

      {/* Machine Learning Pipeline Architecture Diagram */}
      <div className="glass-panel rounded-2xl p-6 space-y-6">
        <div className="flex items-center justify-between border-b border-slate-800/80 pb-3">
          <div>
            <h3 className="text-base font-bold text-white font-['Outfit']">
              Machine Learning Pipeline Flow
            </h3>
            <p className="text-xs text-slate-400">Step-by-step transformation from raw UCI records to live API inference</p>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-2">
            <div className="w-7 h-7 rounded-lg bg-cyan-500/20 text-cyan-400 font-bold text-xs flex items-center justify-center font-mono">
              01
            </div>
            <h4 className="text-xs font-bold text-white">UCI Dataset (12,330)</h4>
            <p className="text-[11px] text-slate-400 leading-relaxed">
              10 numerical and 8 categorical attributes. Target variable <code className="text-slate-300">Revenue</code> (0 = No Purchase, 1 = Purchase).
            </p>
          </div>

          <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-2">
            <div className="w-7 h-7 rounded-lg bg-indigo-500/20 text-indigo-400 font-bold text-xs flex items-center justify-center font-mono">
              02
            </div>
            <h4 className="text-xs font-bold text-white">Feature Engineering</h4>
            <p className="text-[11px] text-slate-400 leading-relaxed">
              Calculates TotalPages, TotalDuration, AvgTimePerPage, ProductPageShare, ProductDurationShare, and ExitBounceGap.
            </p>
          </div>

          <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-2">
            <div className="w-7 h-7 rounded-lg bg-purple-500/20 text-purple-400 font-bold text-xs flex items-center justify-center font-mono">
              03
            </div>
            <h4 className="text-xs font-bold text-white">Preprocessing Pipeline</h4>
            <p className="text-[11px] text-slate-400 leading-relaxed">
              ColumnTransformer with SimpleImputer (median), StandardScaler for numericals, and OneHotEncoder for categoricals.
            </p>
          </div>

          <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-2">
            <div className="w-7 h-7 rounded-lg bg-emerald-500/20 text-emerald-400 font-bold text-xs flex items-center justify-center font-mono">
              04
            </div>
            <h4 className="text-xs font-bold text-white">5 Trained ML Models</h4>
            <p className="text-[11px] text-slate-400 leading-relaxed">
              Logistic Regression, k-NN, Decision Tree, Random Forest, and SVM saved as joblib pipelines and exposed via FastAPI.
            </p>
          </div>
        </div>
      </div>

      {/* Algorithms & Metrics Overview */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* Algorithms */}
        <div className="glass-panel rounded-2xl p-6 space-y-4">
          <div className="flex items-center gap-2 text-cyan-400">
            <Cpu className="w-4 h-4" />
            <h3 className="text-base font-bold text-white font-['Outfit']">5 Implemented ML Algorithms</h3>
          </div>

          <div className="space-y-2.5 text-xs text-slate-300">
            <div className="p-3 rounded-xl bg-slate-900/70 border border-slate-800">
              <strong className="text-white">1. Random Forest Classifier:</strong>
              <p className="text-slate-400 text-[11px] mt-0.5">300 bagged decision trees with class weighting. Achieves top ROC-AUC (~0.918) and balanced recall.</p>
            </div>
            <div className="p-3 rounded-xl bg-slate-900/70 border border-slate-800">
              <strong className="text-white">2. Support Vector Machine (SVM):</strong>
              <p className="text-slate-400 text-[11px] mt-0.5">RBF Kernel in high-dimensional transformed feature space with probability calibration.</p>
            </div>
            <div className="p-3 rounded-xl bg-slate-900/70 border border-slate-800">
              <strong className="text-white">3. Logistic Regression:</strong>
              <p className="text-slate-400 text-[11px] mt-0.5">L2 regularized linear model serving as an efficient baseline with high explainability.</p>
            </div>
            <div className="p-3 rounded-xl bg-slate-900/70 border border-slate-800">
              <strong className="text-white">4. Decision Tree:</strong>
              <p className="text-slate-400 text-[11px] mt-0.5">Single CART tree with min_samples_leaf=10 and max_depth=8 to prevent overfitting.</p>
            </div>
            <div className="p-3 rounded-xl bg-slate-900/70 border border-slate-800">
              <strong className="text-white">5. k-Nearest Neighbors (k-NN):</strong>
              <p className="text-slate-400 text-[11px] mt-0.5">Instance-based non-parametric classifier using k=15 scaled Euclidean distance neighbors.</p>
            </div>
          </div>
        </div>

        {/* Metrics */}
        <div className="glass-panel rounded-2xl p-6 space-y-4">
          <div className="flex items-center gap-2 text-emerald-400">
            <BarChart3 className="w-4 h-4" />
            <h3 className="text-base font-bold text-white font-['Outfit']">Evaluation Metrics Explained</h3>
          </div>

          <div className="space-y-2.5 text-xs text-slate-300">
            <div className="p-3 rounded-xl bg-slate-900/70 border border-slate-800">
              <strong className="text-white">Accuracy:</strong>
              <p className="text-slate-400 text-[11px] mt-0.5">(TP + TN) / Total. Often misleading in imbalanced datasets because 84.5% baseline is reached by always guessing 0.</p>
            </div>
            <div className="p-3 rounded-xl bg-slate-900/70 border border-slate-800">
              <strong className="text-white">Precision:</strong>
              <p className="text-slate-400 text-[11px] mt-0.5">TP / (TP + FP). Out of all sessions predicted as purchases, what fraction actually converted?</p>
            </div>
            <div className="p-3 rounded-xl bg-slate-900/70 border border-slate-800">
              <strong className="text-white">Recall (Sensitivity):</strong>
              <p className="text-slate-400 text-[11px] mt-0.5">TP / (TP + FN). What fraction of actual converted buyers were successfully detected?</p>
            </div>
            <div className="p-3 rounded-xl bg-slate-900/70 border border-slate-800">
              <strong className="text-white">F1-Score:</strong>
              <p className="text-slate-400 text-[11px] mt-0.5">2 × (Precision × Recall) / (Precision + Recall). The balanced harmonic mean.</p>
            </div>
            <div className="p-3 rounded-xl bg-slate-900/70 border border-slate-800">
              <strong className="text-white">ROC-AUC:</strong>
              <p className="text-slate-400 text-[11px] mt-0.5">Area Under Receiver Operating Characteristic Curve. Measures ranking discrimination independent of threshold choice.</p>
            </div>
          </div>
        </div>
      </div>

      {/* Tech Stack */}
      <div className="glass-panel rounded-2xl p-6 space-y-4">
        <div className="flex items-center gap-2 text-purple-400">
          <Code className="w-4 h-4" />
          <h3 className="text-base font-bold text-white font-['Outfit']">Technology Stack</h3>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
          <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
            <strong className="text-white block">FastAPI & Python 3.14</strong>
            <span className="text-slate-400 text-[11px]">High-performance async REST API</span>
          </div>
          <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
            <strong className="text-white block">Scikit-Learn & Joblib</strong>
            <span className="text-slate-400 text-[11px]">Pipelines, preprocessing, model serialization</span>
          </div>
          <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
            <strong className="text-white block">React & Vite</strong>
            <span className="text-slate-400 text-[11px]">Modern reactive user interface</span>
          </div>
          <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
            <strong className="text-white block">Tailwind CSS & Recharts</strong>
            <span className="text-slate-400 text-[11px]">Glassmorphic charts and styling</span>
          </div>
        </div>
      </div>
    </div>
  );
}
