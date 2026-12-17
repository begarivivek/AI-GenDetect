import React, { useMemo } from 'react';

const W = 860, H = 300;
const PAD = { top: 20, right: 30, bottom: 60, left: 50 };
const CW = W - PAD.left - PAD.right;
const CH = H - PAD.top - PAD.bottom;

const SERIES = [
  { key: 'train_acc',  label: 'Train Accuracy',  color: '#818cf8' },
  { key: 'val_acc',    label: 'Val Accuracy',    color: '#2dd4bf' },
  { key: 'train_loss', label: 'Train Loss',      color: '#fbbf24' },
  { key: 'val_loss',   label: 'Val Loss',        color: '#f87171' },
];

function buildPath(values, minV, maxV, epochs) {
  return values.map((v, i) => {
    const x = PAD.left + (i / (epochs - 1)) * CW;
    const y = PAD.top + (1 - (v - minV) / (maxV - minV || 1)) * CH;
    return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
  }).join(' ');
}

const TrainingHistory = ({ history }) => {
  if (!history || !history.train_loss || history.train_loss.length === 0) {
    return (
      <div style={card}>
        <h3 style={title}>Training History</h3>
        <p style={{ color: '#9ca3af', textAlign: 'center', padding: 40 }}>No training history available</p>
      </div>
    );
  }

  const epochs = history.train_loss.length;
  const normalize = arr => arr.map(v => v > 1 ? v / 100 : v);

  const train_acc = normalize(history.train_acc);
  const val_acc = normalize(history.val_acc);
  const allValues = [
    ...train_acc, ...val_acc,
    ...history.train_loss, ...history.val_loss,
  ];
  const minV = Math.min(...allValues);
  const maxV = Math.max(...allValues);

  // X axis ticks: every 5 epochs
  const xTicks = Array.from({ length: epochs }, (_, i) => i).filter(i => (i + 1) % 5 === 0 || i === 0);
  // Y axis ticks
  const yTicks = [0, 0.5, 1.0, 1.5, 2.0].filter(t => t >= minV - 0.1 && t <= maxV + 0.1);

  const paths = useMemo(() =>
    SERIES.map(s => ({
      ...s,
      d: buildPath(
        s.key === 'train_acc' ? train_acc :
        s.key === 'val_acc' ? val_acc :
        history[s.key],
        minV,
        maxV,
        epochs
      )
    })),
    [history, minV, maxV, epochs]
  );

  const dotRadius = epochs > 30 ? 2.5 : 4;

  return (
    <div style={card}>
      {/* Title */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 20 }}>
        <svg viewBox="0 0 24 24" fill="none" stroke="#6366f1" strokeWidth={1.8} width={20} height={20}>
          <polyline points="22 7 13.5 15.5 8.5 10.5 2 17" />
          <polyline points="16 7 22 7 22 13" />
        </svg>
        <h3 style={{ margin: 0, fontSize: 16, fontWeight: 600, color: '#1f2937' }}>Training History</h3>
      </div>

      {/* SVG Chart */}
      <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ display: 'block' }}>
        {/* Horizontal grid */}
        {yTicks.map(t => {
          const y = PAD.top + (1 - (t - minV) / (maxV - minV || 1)) * CH;
          return (
            <g key={t}>
              <line x1={PAD.left} y1={y} x2={PAD.left + CW} y2={y} stroke="#e5e7eb" strokeWidth={1} strokeDasharray="4 3" />
              <text x={PAD.left - 6} y={y + 4} fontSize={11} textAnchor="end" fill="#9ca3af">{t}</text>
            </g>
          );
        })}

        {/* Vertical grid + epoch labels */}
        {xTicks.map(i => {
          const x = PAD.left + (i / (epochs - 1)) * CW;
          return (
            <g key={i}>
              <line x1={x} y1={PAD.top} x2={x} y2={PAD.top + CH} stroke="#e5e7eb" strokeWidth={1} strokeDasharray="4 3" />
              <text x={x} y={PAD.top + CH + 16} fontSize={11} textAnchor="middle" fill="#9ca3af">{i + 1}</text>
            </g>
          );
        })}

        {/* Axes */}
        <line x1={PAD.left} y1={PAD.top} x2={PAD.left} y2={PAD.top + CH} stroke="#d1d5db" strokeWidth={1} />
        <line x1={PAD.left} y1={PAD.top + CH} x2={PAD.left + CW} y2={PAD.top + CH} stroke="#d1d5db" strokeWidth={1} />

        {/* Lines + dots */}
        {paths.map(s => (
          <g key={s.key}>
            <path d={s.d} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" />
            {history[s.key].map((v, i) => {
              const x = PAD.left + (i / (epochs - 1)) * CW;
              const y = PAD.top + (1 - (v - minV) / (maxV - minV || 1)) * CH;
              return (
                <circle key={i} cx={x} cy={y} r={dotRadius} fill={s.color} stroke="#fff" strokeWidth={1} opacity={0.85} />
              );
            })}
          </g>
        ))}

        {/* Axis label */}
        <text x={PAD.left + CW / 2} y={H - 8} fontSize={12} textAnchor="middle" fill="#6b7280">Epoch</text>
        <text x={14} y={PAD.top + CH / 2} fontSize={12} textAnchor="middle" fill="#6b7280"
          transform={`rotate(-90, 14, ${PAD.top + CH / 2})`}>Value</text>
      </svg>

      {/* Legend */}
      <div style={{ display: 'flex', justifyContent: 'center', gap: 28, marginTop: 12, flexWrap: 'wrap' }}>
        {SERIES.map(s => (
          <div key={s.key} style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <svg width={20} height={12}>
              <line x1={0} y1={6} x2={14} y2={6} stroke={s.color} strokeWidth={2} />
              <circle cx={7} cy={6} r={3} fill={s.color} stroke="#fff" strokeWidth={1} />
            </svg>
            <span style={{ fontSize: 12, color: '#6b7280' }}>{s.label}</span>
          </div>
        ))}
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
const title = { margin: 0, fontSize: 16, fontWeight: 600, color: '#1f2937' };

export default TrainingHistory;