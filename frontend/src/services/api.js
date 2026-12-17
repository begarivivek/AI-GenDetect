import axios from 'axios';

const API_BASE_URL = 'http://localhost:8000/api';

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30000, // 30 seconds
});

// Prediction endpoints
export const predictImage = async (file) => {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('generate_heatmap', 'true');
  
  try {
    const response = await api.post('/predict/upload', formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    });
    return response.data;
  } catch (error) {
    console.error('Prediction error:', error);
    throw error;
  }
};

export const getModelInfo = async () => {
  try {
    const response = await api.get('/predict/info');
    return response.data;
  } catch (error) {
    console.error('Model info error:', error);
    throw error;
  }
};

// History endpoints
export const getHistory = async (limit = 10) => {
  try {
    const response = await api.get(`/history/?limit=${limit}`);
    return response.data;
  } catch (error) {
    console.error('History error:', error);
    throw error;
  }
};

export const getPredictionById = async (id) => {
  try {
    const response = await api.get(`/history/${id}`);
    return response.data;
  } catch (error) {
    console.error('Get prediction error:', error);
    throw error;
  }
};

// Dashboard endpoints
export const getDashboardStats = async (days = 7, model_name = null) => {
  try {
    const params = new URLSearchParams({ days });
    if (model_name) params.append('model_name', model_name);
    const response = await api.get(`/dashboard/stats?${params}`);
    return response.data;
  } catch (error) {
    console.error('Dashboard stats error:', error);
    throw error;
  }
};

export const getTrends = async (days = 7, interval = 'day', model_name = null) => {
  try {
    const params = new URLSearchParams({ days, interval });
    if (model_name) params.append('model_name', model_name);
    const response = await api.get(`/dashboard/trends?${params}`);
    return response.data;
  } catch (error) {
    console.error('Trends error:', error);
    throw error;
  }
};

export const getPerformanceMetrics = async () => {
  try {
    const response = await api.get('/dashboard/performance');
    return response.data;
  } catch (error) {
    console.error('Performance error:', error);
    throw error;
  }
};

// Health check
export const healthCheck = async () => {
  try {
    const response = await api.get('/health');
    return response.data;
  } catch (error) {
    console.error('Health check error:', error);
    throw error;
  }
};
export const deletePrediction = async (id) => {
  try {
    const response = await api.delete(`/history/${id}`);
    return response.data;
  } catch (error) {
    console.error('Delete prediction error:', error);
    throw error;
  }
};
// Delete multiple predictions (bulk delete)
export const deleteMultiplePredictions = async (ids) => {
  try {
    const response = await api.post('/history/bulk-delete', { ids });
    return response.data;
  } catch (error) {
    console.error('Bulk delete error:', error);
    throw error;
  }
};

// Cleanup old predictions
export const cleanupOldPredictions = async (days = 30) => {
  try {
    const response = await api.delete(`/history/cleanup/${days}`);
    return response.data;
  } catch (error) {
    console.error('Cleanup error:', error);
    throw error;
  }
};
// Add these to your existing api.js file

// Model Management APIs
export const getAvailableModels = async () => {
  try {
    const response = await api.get('/models/');
    return response.data;
  } catch (error) {
    console.error('Get models error:', error);
    throw error;
  }
};

export const getActiveModel = async () => {
  try {
    const response = await api.get('/models/active');
    return response.data;
  } catch (error) {
    console.error('Get active model error:', error);
    throw error;
  }
};

export const switchModel = async (modelName) => {
  try {
    const response = await api.post('/models/switch', { model_name: modelName });
    return response.data;
  } catch (error) {
    console.error('Switch model error:', error);
    throw error;
  }
};

export const getModelComparison = async () => {
  try {
    const response = await api.get('/models/compare');
    return response.data;
  } catch (error) {
    console.error('Get model comparison error:', error);
    throw error;
  }
};

export const getPerformanceSummary = async () => {
  try {
    const response = await api.get('/models/performance/summary');
    return response.data;
  } catch (error) {
    console.error('Get performance summary error:', error);
    throw error;
  }
};
// ============ ANALYTICS API CALLS ============

export const getConfusionMatrix = async (days = 30, generator = null, model_name = null) => {
  try {
    const params = new URLSearchParams({ days });
    if (generator) params.append('generator', generator);
    if (model_name) params.append('model_name', model_name);
    const response = await api.get(`/analytics/confusion-matrix?${params}`);
    return response.data;
  } catch (error) {
    console.error('Get confusion matrix error:', error);
    throw error;
  }
};

export const getROCCurve = async (days = 30, model_name = null) => {
  try {
    const params = new URLSearchParams({ days });
    if (model_name) params.append('model_name', model_name);
    const response = await api.get(`/analytics/roc-curve?${params}`);
    return response.data;
  } catch (error) {
    console.error('Get ROC curve error:', error);
    throw error;
  }
};

export const getPerformanceOverTime = async (days = 30, interval = 'day', model_name = null) => {
  try {
    const params = new URLSearchParams({ days, interval });
    if (model_name) params.append('model_name', model_name);
    const response = await api.get(`/analytics/performance-over-time?${params}`);
    return response.data;
  } catch (error) {
    console.error('Get performance over time error:', error);
    throw error;
  }
};

export const getAnalyticsSummary = async (days = 30, model_name = null) => {
  try {
    const params = new URLSearchParams({ days });
    if (model_name) params.append('model_name', model_name);
    const response = await api.get(`/analytics/summary?${params}`);
    return response.data;
  } catch (error) {
    console.error('Get analytics summary error:', error);
    throw error;
  }
};

export const getConfidenceDistribution = async (days = 30, model_name = null) => {
  try {
    const params = new URLSearchParams({ days });
    if (model_name) params.append('model_name', model_name);
    const response = await api.get(`/analytics/confidence-distribution?${params}`);
    return response.data;
  } catch (error) {
    console.error('Get confidence distribution error:', error);
    throw error;
  }
};

export const getPerGeneratorAccuracy = async (days = 30, model_name = null) => {
  try {
    const params = new URLSearchParams({ days });
    if (model_name) params.append('model_name', model_name);
    const response = await api.get(`/analytics/per-generator?${params}`);
    return response.data;
  } catch (error) {
    console.error('Get per-generator accuracy error:', error);
    throw error;
  }
};

export const getModelInsights = async (model_name = null) => {
  try {
    const params = new URLSearchParams();
    if (model_name) params.append('model_name', model_name);
    const response = await api.get(`/analytics/insights?${params}`);
    return response.data;
  } catch (error) {
    console.error('Get model insights error:', error);
    throw error;
  }
};

export const getPrecisionRecallCurve = async (days = 30) => {
  try {
    const response = await api.get(`/analytics/precision-recall-curve?days=${days}`);
    return response.data;
  } catch (error) {
    console.error('Get PR curve error:', error);
    throw error;
  }
};
export const getTrainingHistory = async (modelName) => {
  try {
    const response = await api.get(`/training/history/${modelName}`);
    return response.data;
  } catch (error) {
    console.error('Get training history error:', error);
    throw error;
  }
};
export default api;