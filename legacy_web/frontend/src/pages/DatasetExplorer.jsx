import React, { useEffect, useState, useCallback } from 'react';
import { 
  Database, 
  Search, 
  Filter, 
  ArrowUpDown, 
  ChevronLeft, 
  ChevronRight, 
  CheckCircle2, 
  XCircle,
  FileSpreadsheet,
  RefreshCw,
  Eye
} from 'lucide-react';
import { api } from '../services/api';

const MONTH_FILTER_OPTIONS = ['all', 'Feb', 'Mar', 'May', 'June', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const VISITOR_FILTER_OPTIONS = [
  { value: 'all', label: 'All Visitor Types' },
  { value: 'Returning_Visitor', label: 'Returning Visitor' },
  { value: 'New_Visitor', label: 'New Visitor' },
  { value: 'Other', label: 'Other' },
];

export default function DatasetExplorer() {
  const [data, setData] = useState([]);
  const [summary, setSummary] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  // Filter & Pagination State
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(15);
  const [totalPages, setTotalPages] = useState(1);
  const [totalFilteredRows, setTotalFilteredRows] = useState(0);

  const [searchTerm, setSearchTerm] = useState('');
  const [revenueFilter, setRevenueFilter] = useState('all');
  const [visitorFilter, setVisitorFilter] = useState('all');
  const [monthFilter, setMonthFilter] = useState('all');
  const [sortBy, setSortBy] = useState('PageValues');
  const [sortOrder, setSortOrder] = useState('desc');

  const fetchDataset = useCallback(async () => {
    try {
      setLoading(true);
      setError(null);
      const res = await api.getDataset({
        page,
        pageSize,
        search: searchTerm,
        revenue: revenueFilter,
        visitorType: visitorFilter,
        month: monthFilter,
        sortBy,
        sortOrder,
      });

      setData(res.data || []);
      setTotalPages(res.totalPages || 1);
      setTotalFilteredRows(res.totalFilteredRows || 0);
      setSummary(res.summary || null);
    } catch (err) {
      setError(err.message || 'Failed to query dataset');
    } finally {
      setLoading(false);
    }
  }, [page, pageSize, searchTerm, revenueFilter, visitorFilter, monthFilter, sortBy, sortOrder]);

  useEffect(() => {
    fetchDataset();
  }, [fetchDataset]);

  const handleSort = (column) => {
    if (sortBy === column) {
      setSortOrder(sortOrder === 'asc' ? 'desc' : 'asc');
    } else {
      setSortBy(column);
      setSortOrder('desc');
    }
    setPage(1);
  };

  const handleSearchChange = (e) => {
    setSearchTerm(e.target.value);
    setPage(1);
  };

  const resetFilters = () => {
    setSearchTerm('');
    setRevenueFilter('all');
    setVisitorFilter('all');
    setMonthFilter('all');
    setSortBy('PageValues');
    setSortOrder('desc');
    setPage(1);
  };

  return (
    <div className="space-y-8 pb-16">
      {/* Page Title & Intro */}
      <div className="glass-panel rounded-2xl p-6 sm:p-8 flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-cyan-500/10 border border-cyan-500/30 text-cyan-400 text-xs font-semibold uppercase tracking-wider mb-2">
            <Database className="w-3.5 h-3.5" />
            Raw Data Catalog
          </div>
          <h2 className="text-2xl sm:text-3xl font-black text-white font-['Outfit']">
            UCI Dataset Explorer
          </h2>
          <p className="text-xs sm:text-sm text-slate-400 mt-1 max-w-2xl">
            Live interactive view into 12,330 recorded sessions from the UCI Machine Learning Repository with multi-attribute filtering, search, and dynamic sorting.
          </p>
        </div>

        {/* Summary Badges */}
        {summary && (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 w-full md:w-auto">
            <div className="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800 text-center">
              <span className="text-[10px] text-slate-400 block font-semibold uppercase">Total Rows</span>
              <span className="text-sm font-bold text-white font-mono">{summary.totalSessions.toLocaleString()}</span>
            </div>
            <div className="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800 text-center">
              <span className="text-[10px] text-slate-400 block font-semibold uppercase">Columns</span>
              <span className="text-sm font-bold text-cyan-400 font-mono">{summary.columns}</span>
            </div>
            <div className="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800 text-center">
              <span className="text-[10px] text-emerald-400 block font-semibold uppercase">Purchases</span>
              <span className="text-sm font-bold text-emerald-300 font-mono">{summary.purchaseSessions.toLocaleString()}</span>
            </div>
            <div className="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800 text-center">
              <span className="text-[10px] text-slate-400 block font-semibold uppercase">Non-Purchases</span>
              <span className="text-sm font-bold text-slate-300 font-mono">{summary.nonPurchaseSessions.toLocaleString()}</span>
            </div>
          </div>
        )}
      </div>

      {/* Filter and Search Controls Bar */}
      <div className="glass-panel rounded-2xl p-5 space-y-4">
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
          {/* Search Box */}
          <div className="relative">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              placeholder="Search Month, Visitor..."
              value={searchTerm}
              onChange={handleSearchChange}
              className="w-full bg-slate-900/80 border border-slate-700/80 rounded-xl pl-9 pr-3 py-2 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-cyan-400"
            />
          </div>

          {/* Revenue Filter */}
          <div>
            <select
              value={revenueFilter}
              onChange={(e) => { setRevenueFilter(e.target.value); setPage(1); }}
              className="w-full bg-slate-900/80 border border-slate-700/80 rounded-xl px-3 py-2 text-xs text-white focus:outline-none focus:border-cyan-400 cursor-pointer"
            >
              <option value="all">All Revenue Outcomes</option>
              <option value="purchase">Revenue: Purchase Only (1)</option>
              <option value="no_purchase">Revenue: No Purchase (0)</option>
            </select>
          </div>

          {/* Visitor Type Filter */}
          <div>
            <select
              value={visitorFilter}
              onChange={(e) => { setVisitorFilter(e.target.value); setPage(1); }}
              className="w-full bg-slate-900/80 border border-slate-700/80 rounded-xl px-3 py-2 text-xs text-white focus:outline-none focus:border-cyan-400 cursor-pointer"
            >
              {VISITOR_FILTER_OPTIONS.map((v) => (
                <option key={v.value} value={v.value}>{v.label}</option>
              ))}
            </select>
          </div>

          {/* Month Filter */}
          <div>
            <select
              value={monthFilter}
              onChange={(e) => { setMonthFilter(e.target.value); setPage(1); }}
              className="w-full bg-slate-900/80 border border-slate-700/80 rounded-xl px-3 py-2 text-xs text-white focus:outline-none focus:border-cyan-400 cursor-pointer"
            >
              {MONTH_FILTER_OPTIONS.map((m) => (
                <option key={m} value={m}>{m === 'all' ? 'All Months' : m}</option>
              ))}
            </select>
          </div>

          {/* Page Size & Reset */}
          <div className="flex items-center gap-2">
            <select
              value={pageSize}
              onChange={(e) => { setPageSize(Number(e.target.value)); setPage(1); }}
              className="w-1/2 bg-slate-900/80 border border-slate-700/80 rounded-xl px-2 py-2 text-xs text-white focus:outline-none focus:border-cyan-400 cursor-pointer"
            >
              <option value={10}>10 / page</option>
              <option value={15}>15 / page</option>
              <option value={25}>25 / page</option>
              <option value={50}>50 / page</option>
            </select>

            <button
              onClick={resetFilters}
              className="w-1/2 flex items-center justify-center gap-1.5 px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs font-semibold border border-slate-700 cursor-pointer transition-colors"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              <span>Reset</span>
            </button>
          </div>
        </div>

        {/* Filter Summary Breadcrumb */}
        <div className="flex items-center justify-between text-xs text-slate-400 pt-1 border-t border-slate-800/60">
          <span>
            Showing <strong>{data.length}</strong> of <strong>{totalFilteredRows.toLocaleString()}</strong> matching sessions
          </span>
          <span className="font-mono text-slate-400">
            Sorted by: <strong className="text-cyan-400">{sortBy}</strong> ({sortOrder.toUpperCase()})
          </span>
        </div>
      </div>

      {/* Dataset Table */}
      <div className="glass-panel rounded-2xl overflow-hidden">
        <div className="overflow-x-auto min-h-[300px]">
          {loading ? (
            <div className="flex flex-col items-center justify-center py-24 space-y-3">
              <div className="w-8 h-8 rounded-full border-2 border-cyan-500/20 border-t-cyan-500 animate-spin" />
              <span className="text-xs text-slate-400 font-medium">Filtering & loading rows...</span>
            </div>
          ) : error ? (
            <div className="p-8 text-center text-rose-400 text-xs font-mono">{error}</div>
          ) : data.length === 0 ? (
            <div className="p-12 text-center text-slate-400 text-xs">
              No sessions found matching current filter criteria.
            </div>
          ) : (
            <table className="w-full text-left text-xs whitespace-nowrap">
              <thead className="bg-slate-900/90 text-slate-400 font-bold uppercase tracking-wider border-b border-slate-800">
                <tr>
                  {[
                    { id: 'Administrative', label: 'Admin' },
                    { id: 'Administrative_Duration', label: 'Admin Dur' },
                    { id: 'Informational', label: 'Info' },
                    { id: 'Informational_Duration', label: 'Info Dur' },
                    { id: 'ProductRelated', label: 'Product' },
                    { id: 'ProductRelated_Duration', label: 'Product Dur' },
                    { id: 'BounceRates', label: 'Bounce' },
                    { id: 'ExitRates', label: 'Exit' },
                    { id: 'PageValues', label: 'Page Value' },
                    { id: 'SpecialDay', label: 'Special' },
                    { id: 'Month', label: 'Month' },
                    { id: 'VisitorType', label: 'Visitor Type' },
                    { id: 'Weekend', label: 'Weekend' },
                    { id: 'Revenue', label: 'Revenue (Target)' },
                  ].map((col) => (
                    <th
                      key={col.id}
                      onClick={() => handleSort(col.id)}
                      className="px-4 py-3.5 cursor-pointer hover:text-white transition-colors group"
                    >
                      <div className="flex items-center gap-1.5">
                        <span>{col.label}</span>
                        <ArrowUpDown className={`w-3 h-3 transition-colors ${sortBy === col.id ? 'text-cyan-400' : 'text-slate-600 group-hover:text-slate-400'}`} />
                      </div>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono">
                {data.map((row, idx) => (
                  <tr key={idx} className="hover:bg-slate-800/30 transition-colors">
                    <td className="px-4 py-3 text-slate-300">{row.Administrative}</td>
                    <td className="px-4 py-3 text-slate-400">{Number(row.Administrative_Duration).toFixed(1)}s</td>
                    <td className="px-4 py-3 text-slate-300">{row.Informational}</td>
                    <td className="px-4 py-3 text-slate-400">{Number(row.Informational_Duration).toFixed(1)}s</td>
                    <td className="px-4 py-3 font-semibold text-slate-200">{row.ProductRelated}</td>
                    <td className="px-4 py-3 text-slate-400">{Number(row.ProductRelated_Duration).toFixed(1)}s</td>
                    <td className="px-4 py-3 text-slate-400">{(Number(row.BounceRates) * 100).toFixed(1)}%</td>
                    <td className="px-4 py-3 text-slate-400">{(Number(row.ExitRates) * 100).toFixed(1)}%</td>
                    <td className="px-4 py-3 font-bold text-emerald-400">{Number(row.PageValues).toFixed(2)}</td>
                    <td className="px-4 py-3 text-slate-400">{row.SpecialDay}</td>
                    <td className="px-4 py-3 font-sans text-slate-300 font-medium">{row.Month}</td>
                    <td className="px-4 py-3 font-sans">
                      <span className={`px-2 py-0.5 rounded text-[10px] font-semibold ${
                        row.VisitorType === 'Returning_Visitor' 
                          ? 'bg-slate-800 text-slate-300 border border-slate-700' 
                          : 'bg-cyan-500/10 text-cyan-300 border border-cyan-500/30'
                      }`}>
                        {String(row.VisitorType).replace('_', ' ')}
                      </span>
                    </td>
                    <td className="px-4 py-3 font-sans">
                      {row.Weekend ? (
                        <span className="text-indigo-400 font-semibold">Yes</span>
                      ) : (
                        <span className="text-slate-500">No</span>
                      )}
                    </td>
                    <td className="px-4 py-3 font-sans">
                      {row.Revenue ? (
                        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-bold bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
                          <CheckCircle2 className="w-3 h-3" />
                          Purchase (1)
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold bg-slate-800 text-slate-400 border border-slate-700">
                          <XCircle className="w-3 h-3 text-slate-500" />
                          No (0)
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>

        {/* Pagination Footer */}
        <div className="p-4 bg-slate-900/80 border-t border-slate-800 flex flex-col sm:flex-row items-center justify-between gap-3 text-xs">
          <span className="text-slate-400">
            Page <strong className="text-white">{page}</strong> of <strong className="text-white">{totalPages}</strong>
          </span>

          <div className="flex items-center gap-1.5">
            <button
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="p-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 disabled:opacity-30 disabled:hover:bg-slate-800 transition-colors cursor-pointer"
            >
              <ChevronLeft className="w-4 h-4" />
            </button>

            {/* Page number jump */}
            <span className="px-3 py-1 rounded bg-slate-800 border border-slate-700 text-cyan-400 font-mono font-bold">
              {page}
            </span>

            <button
              disabled={page >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              className="p-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 disabled:opacity-30 disabled:hover:bg-slate-800 transition-colors cursor-pointer"
            >
              <ChevronRight className="w-4 h-4" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
