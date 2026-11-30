const BASE_URL = '/api';

/**
 * Handles API fetch with error handling and json parsing.
 */
async function apiRequest(endpoint, options = {}) {
  const url = `${BASE_URL}${endpoint}`;
  try {
    const response = await fetch(url, {
      headers: {
        'Content-Type': 'application/json',
        ...options.headers,
      },
      ...options,
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(errorData.detail || `HTTP error ${response.status}: ${response.statusText}`);
    }

    return await response.json();
  } catch (error) {
    console.error(`API Error on [${endpoint}]:`, error);
    throw error;
  }
}

export const api = {
  // System Health
  getHealth: () => apiRequest('/health'),

  // Dashboard Summary & Top-Level KPIs
  getStats: () => apiRequest('/stats'),

  // Model Evaluation & Performance Metrics
  getModels: () => apiRequest('/models'),

  // Exploratory Data Analysis & Statistics
  getEDA: () => apiRequest('/eda'),

  // Random Forest Feature Importance
  getFeatureImportance: () => apiRequest('/feature-importance'),

  // Paginated Dataset Explorer
  getDataset: (params = {}) => {
    const query = new URLSearchParams();
    if (params.page) query.append('page', params.page);
    if (params.pageSize) query.append('page_size', params.pageSize);
    if (params.search) query.append('search', params.search);
    if (params.revenue) query.append('revenue', params.revenue);
    if (params.visitorType) query.append('visitor_type', params.visitorType);
    if (params.month) query.append('month', params.month);
    if (params.sortBy) query.append('sort_by', params.sortBy);
    if (params.sortOrder) query.append('sort_order', params.sortOrder);

    return apiRequest(`/dataset?${query.toString()}`);
  },

  // Real-time Shopper Intention Prediction
  predict: (payload) =>
    apiRequest('/predict', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
};
