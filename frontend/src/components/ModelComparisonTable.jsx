import React from 'react';

const ModelComparisonTable = ({ models, activeModel }) => {
  if (!models || models.length === 0) {
    return (
      <div style={card}>
        <h3 style={titleStyle}>Model Comparison</h3>
        <p style={{ color: '#9ca3af', textAlign: 'center', padding: 32 }}>No model data available</p>
      </div>
    );
  }

  const best = {
    accuracy:  Math.max(...models.map(m => m.accuracy)),
    precision: Math.max(...models.map(m => m.precision)),
    recall:    Math.max(...models.map(m => m.recall)),
    f1:        Math.max(...models.map(m => m.f1)),
    auc:       Math.max(...models.map(m => m.auc)),
  };

  const fmt = (v, isBest) => (
    <span style={{
      fontSize: 14,
      fontWeight: isBest ? 700 : 400,
      color: isBest ? '#111827' : '#374151',
    }}>
      {v}
    </span>
  );

  return (
    <div style={card}>
      <h3 style={titleStyle}>Model Comparison</h3>

      <div style={{ overflowX: 'auto' }}>
        <table style={{ width: '100%', borderCollapse: 'collapse' }}>
          <thead>
            <tr style={{ borderBottom: '1px solid #f3f4f6' }}>
              {['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC'].map(h => (
                <th key={h} style={{
                  padding: '10px 16px',
                  textAlign: h === 'Model' ? 'left' : 'center',
                  fontSize: 13,
                  fontWeight: 600,
                  color: '#6b7280',
                }}>
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {models.map((m, idx) => {
              const isActive = m.key === activeModel;
              return (
                <tr
                  key={m.name}
                  style={{
                    borderBottom: idx < models.length - 1 ? '1px solid #f9fafb' : 'none',
                    background: isActive ? '#f5f3ff' : 'transparent',
                  }}
                >
                  <td style={{ padding: '14px 16px' }}>
                    <span style={{ fontSize: 14, fontWeight: 600, color: '#111827' }}>{m.name}</span>
                    {isActive && (
                      <span style={{
                        marginLeft: 8, fontSize: 11,
                        background: '#ede9fe', color: '#7c3aed',
                        padding: '2px 7px', borderRadius: 99, fontWeight: 500,
                      }}>
                        Active
                      </span>
                    )}
                  </td>
                  <td style={{ padding: '14px 16px', textAlign: 'center' }}>
                    {fmt(`${m.accuracy}%`, m.accuracy === best.accuracy)}
                  </td>
                  <td style={{ padding: '14px 16px', textAlign: 'center' }}>
                    {fmt(`${m.precision}%`, m.precision === best.precision)}
                  </td>
                  <td style={{ padding: '14px 16px', textAlign: 'center' }}>
                    {fmt(`${m.recall}%`, m.recall === best.recall)}
                  </td>
                  <td style={{ padding: '14px 16px', textAlign: 'center' }}>
                    {fmt(`${m.f1}%`, m.f1 === best.f1)}
                  </td>
                  <td style={{ padding: '14px 16px', textAlign: 'center' }}>
                    {fmt(m.auc.toFixed(4), m.auc === best.auc)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
};

const card = {
  background: '#ffffff',
  borderRadius: 16,
  padding: 24,
  boxShadow: '0 1px 6px rgba(0,0,0,0.07)',
};
const titleStyle = { margin: '0 0 20px', fontSize: 16, fontWeight: 600, color: '#1f2937' };

export default ModelComparisonTable;