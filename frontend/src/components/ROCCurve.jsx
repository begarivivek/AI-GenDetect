import React, { useMemo } from 'react';

const W = 340, H = 260;
const PAD = { top: 16, right: 16, bottom: 50, left: 50 };
const CW = W - PAD.left - PAD.right;
const CH = H - PAD.top - PAD.bottom;

const toSVG = ({ fpr, tpr }) => ({
  x: PAD.left + fpr * CW,
  y: PAD.top + (1 - tpr) * CH,
});

const ROCCurve = ({ data }) => {
  // Check if real fpr/tpr data is provided
  const hasRealData = data?.fpr && data?.tpr && Array.isArray(data.fpr) && data.fpr.length > 0;
  
  const auc = data?.auc ?? 0.95;
  const gini = (auc * 2 - 1).toFixed(4);

  // Use real data if available, otherwise generate synthetic curve
  const points = useMemo(() => {
    if (hasRealData) {
      // Use real fpr/tpr points from data
      return data.fpr.map((fpr, i) => ({ fpr, tpr: data.tpr[i] }));
    } else {
      // Fallback: generate synthetic curve from AUC
      const pts = [];
      for (let i = 0; i <= 100; i++) {
        const fpr = i / 100;
        const tpr = Math.pow(fpr, 1 / (3 * (1 - auc) + 0.3));
        pts.push({ fpr, tpr: Math.min(1, tpr) });
      }
      return pts;
    }
  }, [hasRealData, data, auc]);

  const curvePath = points.map((p, i) => {
    const { x, y } = toSVG(p);
    return i === 0 ? `M ${x} ${y}` : `L ${x} ${y}`;
  }).join(' ');

  const fillPath = curvePath
    + ` L ${toSVG({ fpr: 1, tpr: 0 }).x} ${toSVG({ fpr: 1, tpr: 0 }).y}`
    + ` L ${toSVG({ fpr: 0, tpr: 0 }).x} ${toSVG({ fpr: 0, tpr: 0 }).y} Z`;

  const diagStart = toSVG({ fpr: 0, tpr: 0 });
  const diagEnd   = toSVG({ fpr: 1, tpr: 1 });

  const xTicks = [0, 0.2, 0.4, 0.6, 0.8, 1];
  const yTicks = [0, 0.25, 0.5, 0.75, 1];

  return (
    <div style={card}>
      {/* Title */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 20 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <svg viewBox="0 0 24 24" fill="none" stroke="#6366f1" strokeWidth={1.8} width={20} height={20}>
            <polyline points="22 12 18 12 15 21 9 3 6 12 2 12" />
          </svg>
          <h3 style={{ margin: 0, fontSize: 16, fontWeight: 600, color: '#1f2937' }}>ROC Curve</h3>
        </div>
        <span style={{ fontSize: 13, color: '#6b7280' }}>AUC = {auc.toFixed(4)}</span>
      </div>

      {/* SVG Chart */}
      <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ display: 'block' }}>
        {/* Grid lines */}
        {yTicks.map(t => {
          const y = PAD.top + (1 - t) * CH;
          return (
            <g key={t}>
              <line x1={PAD.left} y1={y} x2={PAD.left + CW} y2={y} stroke="#e5e7eb" strokeWidth={1} strokeDasharray="3 3" />
              <text x={PAD.left - 6} y={y + 4} fontSize={10} textAnchor="end" fill="#9ca3af">{t}</text>
            </g>
          );
        })}
        {xTicks.map(t => {
          const x = PAD.left + t * CW;
          return (
            <g key={t}>
              <line x1={x} y1={PAD.top} x2={x} y2={PAD.top + CH} stroke="#e5e7eb" strokeWidth={1} strokeDasharray="3 3" />
              <text x={x} y={PAD.top + CH + 14} fontSize={10} textAnchor="middle" fill="#9ca3af">{t}</text>
            </g>
          );
        })}

        {/* Fill under ROC */}
        <path d={fillPath} fill="url(#rocGrad)" opacity={0.35} />

        {/* Diagonal reference */}
        <line x1={diagStart.x} y1={diagStart.y} x2={diagEnd.x} y2={diagEnd.y}
          stroke="#d1d5db" strokeWidth={1.5} strokeDasharray="5 4" />

        {/* ROC curve */}
        <path d={curvePath} fill="none" stroke="#6366f1" strokeWidth={2.5} strokeLinecap="round" strokeLinejoin="round" />

        {/* Gradient def */}
        <defs>
          <linearGradient id="rocGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#6366f1" />
            <stop offset="100%" stopColor="#6366f1" stopOpacity={0} />
          </linearGradient>
        </defs>

        {/* Axis labels */}
        <text x={PAD.left + CW / 2} y={H - 4} fontSize={11} textAnchor="middle" fill="#6b7280">
          False Positive Rate
        </text>
        <text
          x={12}
          y={PAD.top + CH / 2}
          fontSize={11}
          textAnchor="middle"
          fill="#6b7280"
          transform={`rotate(-90, 12, ${PAD.top + CH / 2})`}
        >
          True Positive Rate
        </text>
      </svg>

      {/* AUC + Gini */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12, marginTop: 16 }}>
        <div style={{ background: '#eff6ff', borderRadius: 10, padding: '12px 14px', textAlign: 'center' }}>
          <p style={{ margin: 0, fontSize: 12, color: '#3b82f6', fontWeight: 500 }}>AUC Score</p>
          <p style={{ margin: '4px 0 0', fontSize: 22, fontWeight: 700, color: '#2563eb' }}>{auc.toFixed(4)}</p>
          <p style={{ margin: '2px 0 0', fontSize: 11, color: '#93c5fd' }}>Area Under Curve</p>
        </div>
        <div style={{ background: '#faf5ff', borderRadius: 10, padding: '12px 14px', textAlign: 'center' }}>
          <p style={{ margin: 0, fontSize: 12, color: '#9333ea', fontWeight: 500 }}>Gini Coefficient</p>
          <p style={{ margin: '4px 0 0', fontSize: 22, fontWeight: 700, color: '#7c3aed' }}>{gini}</p>
          <p style={{ margin: '2px 0 0', fontSize: 11, color: '#c4b5fd' }}>2×AUC − 1</p>
        </div>
      </div>

      <p style={{ margin: '12px 0 0', fontSize: 11, color: '#9ca3af', textAlign: 'center' }}>
        AUC = 0.5 (No discrimination) | AUC = 1.0 (Perfect discrimination)
      </p>
    </div>
  );
};

const card = {
  background: '#ffffff',
  borderRadius: 16,
  padding: 24,
  boxShadow: '0 1px 6px rgba(0,0,0,0.07)',
};

export default ROCCurve;