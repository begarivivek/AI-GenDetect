import React from 'react';

const ConfusionMatrix = ({ data }) => {
  if (!data || !data.matrix) {
    return (
      <div style={card}>
        <p style={{ color: '#9ca3af', textAlign: 'center', padding: 40 }}>No confusion matrix data available</p>
      </div>
    );
  }

  const matrix = data.matrix;
  const tn = matrix[0]?.[0] || 0;
  const fp = matrix[0]?.[1] || 0;
  const fn = matrix[1]?.[0] || 0;
  const tp = matrix[1]?.[1] || 0;
  const total = tn + fp + fn + tp;
  const pct = v => total > 0 ? ((v / total) * 100).toFixed(1) : '0.0';

  const cells = [
    { value: tn, pct: pct(tn), label: '',  dark: true  },
    { value: fp, pct: pct(fp), label: '',  dark: false },
    { value: fn, pct: pct(fn), label: '',  dark: false },
    { value: tp, pct: pct(tp), label: '',  dark: true  },
  ];

  return (
    <div style={card}>
      {/* Title */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 20 }}>
        <svg viewBox="0 0 24 24" fill="none" stroke="#6366f1" strokeWidth={1.8} width={20} height={20}>
          <rect x="3" y="3" width="7" height="7" rx="1" />
          <rect x="14" y="3" width="7" height="7" rx="1" />
          <rect x="3" y="14" width="7" height="7" rx="1" />
          <rect x="14" y="14" width="7" height="7" rx="1" />
        </svg>
        <h3 style={{ margin: 0, fontSize: 16, fontWeight: 600, color: '#1f2937' }}>Confusion Matrix</h3>
      </div>

      {/* Column headers */}
      <div style={{ display: 'grid', gridTemplateColumns: '100px 1fr 1fr', marginBottom: 6 }}>
        <div />
        <p style={colHeader}>Predicted REAL</p>
        <p style={colHeader}>Predicted FAKE</p>
      </div>

      {/* Rows */}
      {[['Actual REAL', tn, fp], ['Actual FAKE', fn, tp]].map(([rowLabel, left, right], ri) => (
        <div key={ri} style={{ display: 'grid', gridTemplateColumns: '100px 1fr 1fr', gap: 10, marginBottom: 10 }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'flex-end', paddingRight: 12 }}>
            <span style={{ fontSize: 13, fontWeight: 600, color: '#374151' }}>{rowLabel}</span>
          </div>
          {[left, right].map((val, ci) => {
            const isDiag = ri === ci;
            return (
              <div
                key={ci}
                style={{
                  background: isDiag ? '#6366f1' : '#c7d2fe',
                  borderRadius: 12,
                  padding: '22px 12px',
                  textAlign: 'center',
                  minHeight: 90,
                  display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center',
                }}
              >
                <span style={{ fontSize: 28, fontWeight: 700, color: isDiag ? '#ffffff' : '#4f46e5' }}>
                  {val.toLocaleString()}
                </span>
                <span style={{ fontSize: 13, color: isDiag ? 'rgba(255,255,255,0.8)' : '#6366f1', marginTop: 2 }}>
                  {pct(val)}%
                </span>
              </div>
            );
          })}
        </div>
      ))}

      {/* Bottom stats */}
      {data.metrics && (
        <div style={{ marginTop: 18, display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
          {[
            ['True Positive', tp],
            ['True Negative', tn],
            ['False Positive', fp],
            ['False Negative', fn],
          ].map(([label, val]) => (
            <p key={label} style={{ margin: 0, fontSize: 13, color: '#374151' }}>
              <strong>{label}:</strong> {val.toLocaleString()}
            </p>
          ))}
        </div>
      )}

      {/* Metric row */}
      {data.metrics && (
        <div style={{ marginTop: 16, paddingTop: 16, borderTop: '1px solid #f3f4f6', display: 'grid', gridTemplateColumns: 'repeat(4,1fr)', gap: 8, textAlign: 'center' }}>
          {[
            ['Accuracy',  (data.metrics.accuracy  * 100).toFixed(2) + '%'],
            ['Precision', (data.metrics.precision * 100).toFixed(2) + '%'],
            ['Recall',    (data.metrics.recall    * 100).toFixed(2) + '%'],
            ['F1 Score',  (data.metrics.f1_score  * 100).toFixed(2) + '%'],
          ].map(([label, val]) => (
            <div key={label}>
              <p style={{ margin: 0, fontSize: 11, color: '#9ca3af' }}>{label}</p>
              <p style={{ margin: '2px 0 0', fontSize: 14, fontWeight: 700, color: '#111827' }}>{val}</p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};

const card = {
  background: '#ffffff',
  borderRadius: 16,
  padding: 24,
  boxShadow: '0 1px 6px rgba(0,0,0,0.07)',
};

const colHeader = {
  margin: 0,
  fontSize: 13,
  fontWeight: 600,
  color: '#374151',
  textAlign: 'center',
};

export default ConfusionMatrix;