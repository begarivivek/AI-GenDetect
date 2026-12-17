import React, { useState, useEffect } from 'react';
import { format } from 'date-fns';
import {
  getHistory,
  getPredictionById,
  deletePrediction,
  deleteMultiplePredictions,
  cleanupOldPredictions
} from '../services/api';
import {
  ArrowPathIcon,
  TrashIcon,
  ExclamationTriangleIcon,
  XCircleIcon,
} from '@heroicons/react/24/outline';

const History = () => {
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(true);
  const [selectedPrediction, setSelectedPrediction] = useState(null);
  const [showModal, setShowModal] = useState(false);
  const [page, setPage] = useState(1);
  const [hasMore, setHasMore] = useState(true);

  // Selection state
  const [selectedIds, setSelectedIds] = useState([]);
  const [selectAll, setSelectAll] = useState(false);

  // Delete confirmation
  const [showDeleteConfirm, setShowDeleteConfirm] = useState(false);
  const [deleteType, setDeleteType] = useState('single');
  const [deleteId, setDeleteId] = useState(null);
  const [cleanupDays, setCleanupDays] = useState(30);

  // Message state
  const [message, setMessage] = useState({ type: '', text: '' });

  useEffect(() => {
    fetchHistory();
  }, [page]);

  const fetchHistory = async () => {
    setLoading(true);
    try {
      const data = await getHistory(page * 10);
      setHistory(data);
      setHasMore(data.length === page * 10);
      setSelectedIds([]);
      setSelectAll(false);
    } catch (error) {
      showMessage('error', 'Failed to fetch history');
    } finally {
      setLoading(false);
    }
  };

  const showMessage = (type, text) => {
    setMessage({ type, text });
    setTimeout(() => setMessage({ type: '', text: '' }), 3000);
  };

  const handleViewDetails = async (id) => {
    try {
      const prediction = await getPredictionById(id);
      setSelectedPrediction(prediction);
      setShowModal(true);
    } catch (error) {
      showMessage('error', 'Failed to fetch prediction details');
    }
  };

  const handleSelectAll = () => {
    if (selectAll) {
      setSelectedIds([]);
    } else {
      setSelectedIds(history.map(item => item.id));
    }
    setSelectAll(!selectAll);
  };

  const handleSelectItem = (id) => {
    if (selectedIds.includes(id)) {
      setSelectedIds(selectedIds.filter(i => i !== id));
      setSelectAll(false);
    } else {
      setSelectedIds([...selectedIds, id]);
      if (selectedIds.length + 1 === history.length) setSelectAll(true);
    }
  };

  const confirmDelete = (type, id = null) => {
    setDeleteType(type);
    setDeleteId(id);
    setShowDeleteConfirm(true);
  };

  const handleDelete = async () => {
    setShowDeleteConfirm(false);
    try {
      switch (deleteType) {
        case 'single':
          await deletePrediction(deleteId);
          showMessage('success', 'Prediction deleted successfully');
          break;
        case 'bulk':
          if (selectedIds.length === 0) { showMessage('error', 'No items selected'); return; }
          const result = await deleteMultiplePredictions(selectedIds);
          showMessage('success', result.message);
          break;
        case 'cleanup':
          await cleanupOldPredictions(cleanupDays);
          showMessage('success', `Deleted predictions older than ${cleanupDays} days`);
          break;
      }
      setPage(1);
      fetchHistory();
    } catch (error) {
      showMessage('error', error.response?.data?.detail || 'Delete failed');
    }
  };

  const handleRefresh = () => {
    setPage(1);
    fetchHistory();
  };

  // Derived stats
  const totalPredictions = history.length;
  const realCount = history.filter(h => h.prediction === 'REAL').length;
  const fakeCount = history.filter(h => h.prediction === 'FAKE').length;

  const stats = [
    { label: 'Total Predictions', value: totalPredictions, color: '#6366f1' },
    { label: 'Real Images',       value: realCount,        color: '#22c55e' },
    { label: 'AI-Generated',      value: fakeCount,        color: '#ef4444' },
  ];

  return (
    <div style={{ minHeight: '100vh', background: '#f0f4f8', fontFamily: "'Inter', sans-serif" }}>
      <div style={{ maxWidth: 1200, margin: '0 auto', padding: '40px 24px' }}>

        {/* Header */}
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 28 }}>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <svg viewBox="0 0 24 24" fill="none" stroke="#6366f1" strokeWidth={2} width={26} height={26}>
                <path d="M3 12a9 9 0 1018 0A9 9 0 003 12z" />
                <path d="M12 7v5l3 3" />
              </svg>
              <h1 style={{ margin: 0, fontSize: 30, fontWeight: 700, color: '#1a1d23' }}>Prediction History</h1>
            </div>
            <p style={{ margin: '6px 0 0 36px', color: '#6b7280', fontSize: 14 }}>
              View all your past image analysis results
            </p>
          </div>

          {/* Controls */}
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <select
              value={cleanupDays}
              onChange={e => setCleanupDays(Number(e.target.value))}
              style={selectStyle}
            >
              <option value={7}>7 days</option>
              <option value={30}>30 days</option>
              <option value={60}>60 days</option>
              <option value={90}>90 days</option>
            </select>
            <button onClick={() => confirmDelete('cleanup')} style={btnSecondary}>
              <TrashIcon style={{ width: 16, height: 16 }} />
              <span>Cleanup</span>
            </button>
            <button onClick={handleRefresh} style={btnSecondary}>
              <ArrowPathIcon style={{ width: 16, height: 16 }} />
              <span>Refresh</span>
            </button>
          </div>
        </div>

        {/* Message */}
        {message.text && (
          <div style={{
            marginBottom: 16, padding: '12px 16px', borderRadius: 10,
            background: message.type === 'success' ? '#f0fdf4' : '#fef2f2',
            color: message.type === 'success' ? '#15803d' : '#dc2626',
            fontSize: 14,
          }}>
            {message.text}
          </div>
        )}

        {/* Stats Cards */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 16, marginBottom: 28 }}>
          {stats.map(s => (
            <div key={s.label} style={{
              background: '#ffffff', borderRadius: 14, padding: '18px 20px',
              boxShadow: '0 1px 6px rgba(0,0,0,0.07)',
            }}>
              <p style={{ margin: 0, fontSize: 32, fontWeight: 700, color: s.color, lineHeight: 1 }}>
                {s.value}
              </p>
              <p style={{ margin: '6px 0 0', fontSize: 13, color: '#6b7280' }}>{s.label}</p>
            </div>
          ))}
        </div>

        {/* Bulk action bar */}
        {selectedIds.length > 0 && (
          <div style={{
            marginBottom: 16, padding: '12px 16px', borderRadius: 10,
            background: '#ede9fe', display: 'flex', justifyContent: 'space-between', alignItems: 'center',
          }}>
            <span style={{ color: '#6d28d9', fontSize: 14 }}>{selectedIds.length} item(s) selected</span>
            <div style={{ display: 'flex', gap: 8 }}>
              <button onClick={() => setSelectedIds([])} style={btnSecondary}>Clear</button>
              <button onClick={() => confirmDelete('bulk')} style={btnDanger}>
                <TrashIcon style={{ width: 15, height: 15 }} />
                <span>Delete Selected</span>
              </button>
            </div>
          </div>
        )}

        {/* Loading */}
        {loading ? (
          <div style={{ display: 'flex', justifyContent: 'center', alignItems: 'center', height: 240 }}>
            <div style={{
              width: 44, height: 44, borderRadius: '50%',
              border: '3px solid #e5e7eb', borderTopColor: '#6366f1',
              animation: 'spin 0.8s linear infinite',
            }} />
          </div>
        ) : history.length === 0 ? (
          <div style={{
            background: '#fff', borderRadius: 16, padding: '60px 0',
            textAlign: 'center', color: '#9ca3af', fontSize: 15,
            boxShadow: '0 1px 6px rgba(0,0,0,0.07)',
          }}>
            No prediction history yet.
          </div>
        ) : (
          <>
            {/* Image Grid */}
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 20 }}>
              {history.map(item => {
                const isFake = item.prediction === 'FAKE';
                const isReal = item.prediction === 'REAL';
                const confidence = (item.confidence * 100).toFixed(1);
                const isSelected = selectedIds.includes(item.id);

                return (
                  <div
                    key={item.id}
                    style={{
                      background: '#ffffff',
                      borderRadius: 16,
                      overflow: 'hidden',
                      boxShadow: isSelected
                        ? '0 0 0 2px #6366f1, 0 4px 16px rgba(0,0,0,0.1)'
                        : '0 2px 12px rgba(0,0,0,0.08)',
                      cursor: 'pointer',
                      transition: 'box-shadow 0.2s',
                      position: 'relative',
                    }}
                    onClick={() => handleViewDetails(item.id)}
                  >
                    {/* Checkbox overlay */}
                    <div
                      style={{ position: 'absolute', top: 10, left: 10, zIndex: 10 }}
                      onClick={e => { e.stopPropagation(); handleSelectItem(item.id); }}
                    >
                      <div style={{
                        width: 22, height: 22, borderRadius: 6,
                        background: isSelected ? '#6366f1' : 'rgba(255,255,255,0.85)',
                        border: `2px solid ${isSelected ? '#6366f1' : '#d1d5db'}`,
                        display: 'flex', alignItems: 'center', justifyContent: 'center',
                        boxShadow: '0 1px 4px rgba(0,0,0,0.15)',
                      }}>
                        {isSelected && (
                          <svg viewBox="0 0 12 12" fill="none" width={12} height={12}>
                            <path d="M2 6l3 3 5-5" stroke="#fff" strokeWidth={1.8} strokeLinecap="round" strokeLinejoin="round" />
                          </svg>
                        )}
                      </div>
                    </div>

                    {/* Image */}
                    <div style={{ position: 'relative', paddingTop: '72%', background: '#f3f4f6' }}>
                      {item.image_url || item.image_path ? (
                        <img
                          src={`http://localhost:8000/${item.image_path}`}
                          alt={item.filename}
                          style={{
                            position: 'absolute', top: 0, left: 0,
                            width: '100%', height: '100%', objectFit: 'cover',
                          }}
                          onError={e => { e.target.style.display = 'none'; }}
                        />
                      ) : (
                        <div style={{
                          position: 'absolute', top: 0, left: 0, width: '100%', height: '100%',
                          display: 'flex', alignItems: 'center', justifyContent: 'center',
                        }}>
                          <svg viewBox="0 0 24 24" fill="none" stroke="#d1d5db" strokeWidth={1.5} width={48} height={48}>
                            <rect x="3" y="3" width="18" height="18" rx="2" />
                            <circle cx="8.5" cy="8.5" r="1.5" />
                            <path d="M21 15l-5-5L5 21" />
                          </svg>
                        </div>
                      )}
                    </div>

                    {/* Card body */}
                    <div style={{ padding: '14px 16px' }}>
                      {/* Badge + Confidence row */}
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 10 }}>
                        <span style={{
                          padding: '4px 10px', borderRadius: 6, fontSize: 12, fontWeight: 700,
                          background: isFake ? '#ef4444' : isReal ? '#111827' : '#f59e0b',
                          color: '#ffffff',
                          letterSpacing: '0.03em',
                        }}>
                          {isFake ? 'AI-GENERATED' : isReal ? 'REAL' : item.prediction || 'UNCERTAIN'}
                        </span>
                        <span style={{ fontSize: 16, fontWeight: 700, color: '#111827' }}>
                          {confidence}%
                        </span>
                      </div>

                      {/* Details */}
                      {[
                        ['Model:', item.model_version ? item.model_version.replace('_v1', '').toUpperCase() : '—'],
                        ['Time:', item.processing_time_ms ? `${item.processing_time_ms}ms` : '—'],
                        ['Date:',  item.timestamp ? format(new Date(item.timestamp), 'MMM d, yyyy') : '—'],
                      ].map(([label, val]) => (
                        <div key={label} style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
                          <span style={{ fontSize: 13, color: '#9ca3af' }}>{label}</span>
                          <span style={{ fontSize: 13, fontWeight: 600, color: '#374151' }}>{val}</span>
                        </div>
                      ))}

                      {/* Delete button */}
                      <div style={{ marginTop: 12, display: 'flex', justifyContent: 'center' }}>
                        <button
                          onClick={e => { e.stopPropagation(); confirmDelete('single', item.id); }}
                          style={{
                            display: 'flex', alignItems: 'center', gap: 6,
                            background: 'none', border: 'none', cursor: 'pointer',
                            color: '#ef4444', fontSize: 13, fontWeight: 500, padding: '4px 8px',
                          }}
                        >
                          <TrashIcon style={{ width: 15, height: 15 }} />
                          Delete
                        </button>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>

            {/* Pagination */}
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: 28 }}>
              <button
                onClick={() => setPage(p => Math.max(1, p - 1))}
                disabled={page === 1}
                style={{ ...btnSecondary, opacity: page === 1 ? 0.4 : 1 }}
              >
                Previous
              </button>
              <span style={{ fontSize: 14, color: '#6b7280' }}>Page {page}</span>
              <button
                onClick={() => setPage(p => p + 1)}
                disabled={!hasMore}
                style={{ ...btnSecondary, opacity: !hasMore ? 0.4 : 1 }}
              >
                Next
              </button>
            </div>
          </>
        )}

        {/* Delete Confirm Modal */}
        {showDeleteConfirm && (
          <div style={overlay}>
            <div style={{ background: '#fff', borderRadius: 16, padding: 32, maxWidth: 420, width: '100%' }}>
              <div style={{ display: 'flex', justifyContent: 'center', marginBottom: 16 }}>
                <div style={{ background: '#fee2e2', borderRadius: '50%', padding: 14 }}>
                  <ExclamationTriangleIcon style={{ width: 32, height: 32, color: '#dc2626' }} />
                </div>
              </div>
              <h3 style={{ textAlign: 'center', fontSize: 18, fontWeight: 600, margin: '0 0 8px' }}>Confirm Delete</h3>
              <p style={{ textAlign: 'center', color: '#6b7280', fontSize: 14, margin: '0 0 24px' }}>
                {deleteType === 'single' && 'Are you sure you want to delete this prediction? This action cannot be undone.'}
                {deleteType === 'bulk' && `Are you sure you want to delete ${selectedIds.length} selected predictions? This action cannot be undone.`}
                {deleteType === 'cleanup' && `Are you sure you want to delete all predictions older than ${cleanupDays} days? This action cannot be undone.`}
              </p>
              <div style={{ display: 'flex', gap: 12 }}>
                <button onClick={() => setShowDeleteConfirm(false)} style={{ ...btnSecondary, flex: 1, justifyContent: 'center' }}>Cancel</button>
                <button onClick={handleDelete} style={{ ...btnDanger, flex: 1, justifyContent: 'center' }}>Delete</button>
              </div>
            </div>
          </div>
        )}

        {/* Details Modal */}
        {showModal && selectedPrediction && (
          <div style={overlay}>
            <div style={{
              background: '#fff', borderRadius: 16, padding: 28,
              maxWidth: 560, width: '100%', maxHeight: '90vh', overflowY: 'auto',
            }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 20 }}>
                <h2 style={{ margin: 0, fontSize: 20, fontWeight: 700 }}>Prediction Details</h2>
                <button onClick={() => setShowModal(false)} style={{ background: 'none', border: 'none', cursor: 'pointer', color: '#6b7280' }}>
                  <XCircleIcon style={{ width: 24, height: 24 }} />
                </button>
              </div>

              {selectedPrediction.image_url || selectedPrediction.image_path ? (
                <img
                  src={`http://localhost:8000/${selectedPrediction.image_path}`}
                  alt={selectedPrediction.filename}
                  style={{ width: '100%', borderRadius: 10, marginBottom: 16, maxHeight: 280, objectFit: 'cover' }}
                />
              ) : null}

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12, marginBottom: 16 }}>
                {[
                  ['Prediction', selectedPrediction.prediction],
                  ['Confidence', `${(selectedPrediction.confidence * 100).toFixed(2)}%`],
                  ['Model', selectedPrediction.model_version ? selectedPrediction.model_version.replace('_v1', '').toUpperCase() : '—'],
                  ['Filename', selectedPrediction.filename],
                  ['Date', selectedPrediction.timestamp ? format(new Date(selectedPrediction.timestamp), 'MMM d, yyyy HH:mm') : '—'],
                  ['Processing Time', selectedPrediction.processing_time_ms ? `${selectedPrediction.processing_time_ms} ms` : '—'],
                ].map(([label, val]) => (
                  <div key={label} style={{ background: '#f9fafb', borderRadius: 8, padding: '10px 12px' }}>
                    <p style={{ margin: 0, fontSize: 11, color: '#9ca3af', fontWeight: 500 }}>{label}</p>
                    <p style={{ margin: '3px 0 0', fontSize: 14, fontWeight: 600, color: '#111827' }}>{val}</p>
                  </div>
                ))}
              </div>

              <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
                <button
                  onClick={() => { setShowModal(false); confirmDelete('single', selectedPrediction.id); }}
                  style={btnDanger}
                >
                  <TrashIcon style={{ width: 15, height: 15 }} />
                  <span>Delete This Prediction</span>
                </button>
              </div>
            </div>
          </div>
        )}
      </div>

      <style>{`@keyframes spin { to { transform: rotate(360deg); } }`}</style>
    </div>
  );
};

// Shared styles
const btnSecondary = {
  display: 'inline-flex', alignItems: 'center', gap: 6,
  padding: '8px 14px', borderRadius: 9, border: '1px solid #e5e7eb',
  background: '#ffffff', color: '#374151', fontSize: 13, fontWeight: 500,
  cursor: 'pointer', transition: 'background 0.15s',
};

const btnDanger = {
  display: 'inline-flex', alignItems: 'center', gap: 6,
  padding: '8px 14px', borderRadius: 9, border: 'none',
  background: '#ef4444', color: '#ffffff', fontSize: 13, fontWeight: 500,
  cursor: 'pointer',
};

const selectStyle = {
  padding: '8px 12px', borderRadius: 9, border: '1px solid #e5e7eb',
  background: '#ffffff', color: '#374151', fontSize: 13, cursor: 'pointer',
};

const overlay = {
  position: 'fixed', inset: 0, background: 'rgba(0,0,0,0.45)',
  display: 'flex', alignItems: 'center', justifyContent: 'center',
  padding: 16, zIndex: 50,
};

export default History;