import React from 'react';

const METRIC_CONFIG = [
  {
    key: 'accuracy',
    label: 'Accuracy',
    sub: 'Overall performance',
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8} width={22} height={22}>
        <circle cx="12" cy="12" r="9" />
        <circle cx="12" cy="12" r="4" />
        <line x1="12" y1="3" x2="12" y2="5" />
        <line x1="12" y1="19" x2="12" y2="21" />
        <line x1="3" y1="12" x2="5" y2="12" />
        <line x1="19" y1="12" x2="21" y2="12" />
      </svg>
    ),
    iconBg: '#ede9fe',
    iconColor: '#7c3aed',
    format: v => `${Number(v || 0).toFixed(2)}%`,
  },
  {
    key: 'precision',
    label: 'Precision',
    sub: 'Positive prediction accuracy',
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8} width={22} height={22}>
        <circle cx="12" cy="12" r="9" />
        <path d="M9 12l2 2 4-4" />
      </svg>
    ),
    iconBg: '#dcfce7',
    iconColor: '#16a34a',
    format: v => `${Number(v || 0).toFixed(2)}%`,
  },
  {
    key: 'recall',
    label: 'Recall',
    sub: 'True positive rate',
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8} width={22} height={22}>
        <polyline points="22 12 18 12 15 21 9 3 6 12 2 12" />
      </svg>
    ),
    iconBg: '#dbeafe',
    iconColor: '#2563eb',
    format: v => `${Number(v || 0).toFixed(2)}%`,
  },
  {
    key: 'f1',
    label: 'F1-Score',
    sub: 'Harmonic mean',
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8} width={22} height={22}>
        <rect x="3" y="3" width="18" height="18" rx="2" />
        <line x1="3" y1="9" x2="21" y2="9" />
        <line x1="3" y1="15" x2="21" y2="15" />
        <line x1="9" y1="3" x2="9" y2="21" />
      </svg>
    ),
    iconBg: '#fce7f3',
    iconColor: '#db2777',
    format: v => `${Number(v || 0).toFixed(2)}%`,
  },
  {
    key: 'auc',
    label: 'AUC Score',
    sub: 'Area under ROC curve',
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8} width={22} height={22}>
        <path d="M12 15a3 3 0 100-6 3 3 0 000 6z" />
        <path d="M5.68 5.68A9 9 0 1018.32 18.32" />
      </svg>
    ),
    iconBg: '#d1fae5',
    iconColor: '#059669',
    format: v => Number(v || 0).toFixed(4),
  },
];

const DashboardStats = ({ metrics }) => {
  if (!metrics) return null;

  return (
    <div style={{ marginTop: 28 }}>
      
      {/* 🔥 Title */}
      <h2 style={{
        fontSize: 16,
        fontWeight: 600,
        color: '#374151',
        marginBottom: 14,
        marginTop: 0
      }}>
        Model Performance Metrics
      </h2>

      {/* Cards */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(5, 1fr)', gap: 16 }}>
        {METRIC_CONFIG.map(cfg => (
          <div
            key={cfg.key}
            style={{
              background: '#ffffff',
              borderRadius: 16,
              padding: '20px 18px',
              boxShadow: '0 1px 6px rgba(0,0,0,0.07)',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
              <p style={{ margin: 0, fontSize: 13, color: '#6b7280', fontWeight: 500 }}>
                {cfg.label}
              </p>
              <div style={{
                width: 38, height: 38, borderRadius: 10,
                background: cfg.iconBg, color: cfg.iconColor,
                display: 'flex', alignItems: 'center', justifyContent: 'center',
              }}>
                {cfg.icon}
              </div>
            </div>

            <p style={{ margin: '10px 0 2px', fontSize: 26, fontWeight: 700, color: '#111827' }}>
              {cfg.format(metrics[cfg.key])}
            </p>

            <p style={{ margin: 0, fontSize: 12, color: '#9ca3af' }}>
              {cfg.sub}
            </p>
          </div>
        ))}
      </div>
    </div>
  );
};

export default DashboardStats;