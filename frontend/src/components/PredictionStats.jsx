import React, { useState } from 'react';
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  BarElement,
  Title,
  Tooltip,
  Legend,
  ArcElement,
} from 'chart.js';
import { Bar, Pie } from 'react-chartjs-2';

ChartJS.register(
  CategoryScale,
  LinearScale,
  BarElement,
  Title,
  Tooltip,
  Legend,
  ArcElement
);

const PredictionStats = ({ predictions, onFilterChange }) => {
  const [activeFilter, setActiveFilter] = useState('week');
  
  if (!predictions) return null;

  const { total, real_count, fake_count, avg_confidence } = predictions;

  // Filter options
  const filters = [
    { key: 'today', label: 'Today', days: 1 },
    { key: 'week', label: 'Week', days: 7 },
    { key: 'month', label: 'Month', days: 30 },
  ];

  const handleFilterClick = (filter) => {
    setActiveFilter(filter.key);
    if (onFilterChange) {
      onFilterChange(filter.days);
    }
  };

  // Bar Chart Data (REAL vs FAKE - 2 bars)
  const barChartData = {
    labels: ['REAL', 'FAKE'],
    datasets: [
      {
        label: 'REAL',
        data: [real_count, 0], // only REAL bar
        backgroundColor: 'rgba(34, 197, 94, 0.7)',
        borderColor: 'rgb(34, 197, 94)',
        borderWidth: 1,
      },
      {
        label: 'FAKE',
        data: [0, fake_count], // only FAKE bar
        backgroundColor: 'rgba(239, 68, 68, 0.7)',
        borderColor: 'rgb(239, 68, 68)',
        borderWidth: 1,
      }
    ],
  };

  // Pie Chart Data (REAL vs FAKE distribution)
  const pieChartData = {
    labels: ['REAL', 'FAKE'],
    datasets: [
      {
        data: [real_count, fake_count],
        backgroundColor: ['#22c55e', '#ef4444'],
        borderColor: ['#16a34a', '#dc2626'],
        borderWidth: 1,
      },
    ],
  };

  const barOptions = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: {
        position: 'top',
      },
      title: {
        display: true,
        text: 'REAL vs FAKE Predictions',
      },
      tooltip: {
        callbacks: {
          label: function(context) {
            const value = context.raw || 0;
            const total = real_count + fake_count;
            const percentage = total > 0 ? ((value / total) * 100).toFixed(1) : 0;
            return `${context.label}: ${value} (${percentage}%)`;
          }
        }
      }
    },
    scales: {
      y: {
        beginAtZero: true,
        title: {
          display: true,
          text: 'Number of Predictions',
        },
        ticks: {
          stepSize: 1,
        },
      },
      x: {
        title: {
          display: true,
          text: 'Class',
        },
      },
    },
  };

  const pieOptions = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: {
        position: 'bottom',
      },
      title: {
        display: true,
        text: 'Distribution',
      },
    },
  };

  const cards = [
    {
      label: 'Total Predictions',
      value: total.toLocaleString(),
      icon: (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8} width={22} height={22}>
          <rect x="3" y="3" width="7" height="7" rx="1" />
          <rect x="14" y="3" width="7" height="7" rx="1" />
          <rect x="3" y="14" width="7" height="7" rx="1" />
          <rect x="14" y="14" width="7" height="7" rx="1" />
        </svg>
      ),
      iconBg: '#ede9fe', iconColor: '#7c3aed',
    },
    {
      label: 'REAL Detected',
      value: real_count.toLocaleString(),
      pct: total > 0 ? ((real_count / total) * 100).toFixed(1) : '0',
      icon: (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8} width={22} height={22}>
          <circle cx="12" cy="12" r="9" />
          <path d="M9 12l2 2 4-4" />
        </svg>
      ),
      iconBg: '#dcfce7', iconColor: '#16a34a',
      barColor: '#22c55e',
    },
    {
      label: 'FAKE Detected',
      value: fake_count.toLocaleString(),
      pct: total > 0 ? ((fake_count / total) * 100).toFixed(1) : '0',
      icon: (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8} width={22} height={22}>
          <circle cx="12" cy="12" r="9" />
          <line x1="15" y1="9" x2="9" y2="15" />
          <line x1="9" y1="9" x2="15" y2="15" />
        </svg>
      ),
      iconBg: '#fee2e2', iconColor: '#dc2626',
      barColor: '#ef4444',
    },
    {
      label: 'Avg Confidence',
      value: `${(avg_confidence * 100).toFixed(1)}%`,
      pct: (avg_confidence * 100).toFixed(1),
      icon: (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8} width={22} height={22}>
          <path d="M12 20h9" />
          <path d="M16.5 3.5a2.121 2.121 0 013 3L7 19l-4 1 1-4L16.5 3.5z" />
        </svg>
      ),
      iconBg: '#dbeafe', iconColor: '#2563eb',
      barColor: '#3b82f6',
    },
  ];

  return (
    <div>
      {/* Filter Buttons */}
      <div style={{ display: 'flex', justifyContent: 'flex-end', marginBottom: 16, gap: 8 }}>
        {filters.map(filter => (
          <button
            key={filter.key}
            onClick={() => handleFilterClick(filter)}
            style={{
              padding: '6px 16px',
              borderRadius: 20,
              border: '1px solid #e5e7eb',
              background: activeFilter === filter.key ? '#6366f1' : '#ffffff',
              color: activeFilter === filter.key ? '#ffffff' : '#6b7280',
              fontSize: 13,
              fontWeight: 500,
              cursor: 'pointer',
              transition: 'all 0.2s',
            }}
          >
            {filter.label}
          </button>
        ))}
      </div>

      {/* Stats Cards */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 16, marginBottom: 24 }}>
        {cards.map((c) => (
          <div
            key={c.label}
            style={{
              background: '#ffffff',
              borderRadius: 16,
              padding: '18px 18px',
              boxShadow: '0 1px 6px rgba(0,0,0,0.07)',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <p style={{ margin: 0, fontSize: 13, color: '#6b7280', fontWeight: 500 }}>{c.label}</p>
              <div style={{
                width: 36, height: 36, borderRadius: 9,
                background: c.iconBg, color: c.iconColor,
                display: 'flex', alignItems: 'center', justifyContent: 'center',
              }}>
                {c.icon}
              </div>
            </div>
            <p style={{ margin: '10px 0 0', fontSize: 26, fontWeight: 700, color: '#111827', lineHeight: 1 }}>
              {c.value}
            </p>
            {c.pct && (
              <div style={{ marginTop: 10 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: '#9ca3af', marginBottom: 4 }}>
                  <span>{c.pct}% of total</span>
                </div>
                <div style={{ height: 4, background: '#f3f4f6', borderRadius: 99 }}>
                  <div style={{
                    height: '100%',
                    width: `${c.pct}%`,
                    background: c.barColor,
                    borderRadius: 99,
                    transition: 'width 0.5s ease',
                  }} />
                </div>
              </div>
            )}
          </div>
        ))}
      </div>

      {/* Charts Section */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 24 }}>
        {/* Bar Chart - REAL vs FAKE Comparison */}
        <div style={{ background: '#ffffff', borderRadius: 16, padding: 20, boxShadow: '0 1px 6px rgba(0,0,0,0.07)' }}>
          {(real_count > 0 || fake_count > 0) ? (
            <div style={{ height: 350 }}>
              <Bar data={barChartData} options={barOptions} />
            </div>
          ) : (
            <div style={{ height: 350, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <p style={{ color: '#9ca3af' }}>No prediction data available</p>
            </div>
          )}
        </div>

        {/* Pie Chart - REAL vs FAKE Distribution */}
        <div style={{ background: '#ffffff', borderRadius: 16, padding: 20, boxShadow: '0 1px 6px rgba(0,0,0,0.07)' }}>
          {(real_count > 0 || fake_count > 0) ? (
            <div style={{ height: 350 }}>
              <Pie data={pieChartData} options={pieOptions} />
            </div>
          ) : (
            <div style={{ height: 350, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <p style={{ color: '#9ca3af' }}>No prediction data available</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default PredictionStats;