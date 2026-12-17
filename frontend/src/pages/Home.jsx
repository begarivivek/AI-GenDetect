import React, { useState, useEffect, useCallback, useRef } from 'react';
import { useDropzone } from 'react-dropzone';
import { predictImage, getAvailableModels, getActiveModel, switchModel } from '../services/api';

// ─── Sparkle SVG Icon ───────────────────────────────────────────────────────
const SparkleIcon = ({ size = 20, color = 'currentColor' }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill={color}>
    <path d="M12 2L13.5 8.5L20 10L13.5 11.5L12 18L10.5 11.5L4 10L10.5 8.5L12 2Z" />
    <path d="M18 2L18.75 4.25L21 5L18.75 5.75L18 8L17.25 5.75L15 5L17.25 4.25L18 2Z" opacity="0.7" />
    <path d="M5 15L5.5 16.5L7 17L5.5 17.5L5 19L4.5 17.5L3 17L4.5 16.5L5 15Z" opacity="0.5" />
  </svg>
);

const EyeIcon = () => (
  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
    <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/>
    <circle cx="12" cy="12" r="3"/>
  </svg>
);

const ShieldIcon = () => (
  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#6366f1" strokeWidth="2">
    <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
  </svg>
);

const CpuIcon = () => (
  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
    <rect x="4" y="4" width="16" height="16" rx="2"/>
    <rect x="9" y="9" width="6" height="6"/>
    <line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/>
    <line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/>
    <line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/>
    <line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/>
  </svg>
);

const UploadIcon = () => (
  <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#6366f1" strokeWidth="1.8">
    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
    <polyline points="17 8 12 3 7 8"/>
    <line x1="12" y1="3" x2="12" y2="15"/>
  </svg>
);

const XIcon = () => (
  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="white" strokeWidth="2.5">
    <line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/>
  </svg>
);

const ChevronDownIcon = ({ flipped }) => (
  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"
    style={{ transform: flipped ? 'rotate(180deg)' : 'none', transition: 'transform 0.2s' }}>
    <polyline points="6 9 12 15 18 9"/>
  </svg>
);

const CheckIcon = () => (
  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#6366f1" strokeWidth="2.5">
    <polyline points="20 6 9 17 4 12"/>
  </svg>
);

const ImageIcon = () => (
  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
    <rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/>
    <polyline points="21 15 16 10 5 21"/>
  </svg>
);

const ClockIcon = () => (
  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
    <circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>
  </svg>
);

const DownloadIcon = () => (
  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
    <polyline points="7 10 12 15 17 10"/>
    <line x1="12" y1="15" x2="12" y2="3"/>
  </svg>
);

const AlertCircleIcon = () => (
  <svg width="44" height="44" viewBox="0 0 24 24" fill="none" stroke="#c7c7cc" strokeWidth="1.5">
    <circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/>
    <line x1="12" y1="16" x2="12.01" y2="16"/>
  </svg>
);

// ─── ImageUpload Component ───────────────────────────────────────────────────
const ImageUpload = ({ onImageSelect, onImageRemove, previewUrl }) => {
  const onDrop = useCallback((acceptedFiles) => {
    if (acceptedFiles.length > 0) {
      const file = acceptedFiles[0];
      const reader = new FileReader();
      reader.onloadend = () => onImageSelect(file, reader.result);
      reader.readAsDataURL(file);
    }
  }, [onImageSelect]);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'image/*': ['.jpeg', '.jpg', '.png', '.webp', '.gif', '.bmp'] },
    maxFiles: 1,
    maxSize: 10485760,
  });

  if (previewUrl) {
    return (
      <div style={{ position: 'relative', borderRadius: 16, overflow: 'hidden', background: '#f8f8fa' }}>
        <img
          src={previewUrl}
          alt="Preview"
          style={{ width: '100%', height: 280, objectFit: 'cover', display: 'block', borderRadius: 12 }}
        />
        {/* Sparkle watermark */}
        <div style={{ position: 'absolute', bottom: 10, right: 10, opacity: 0.5 }}>
          <SparkleIcon size={18} color="#888" />
        </div>
        <button
          onClick={onImageRemove}
          style={{
            position: 'absolute', top: 10, right: 10,
            width: 28, height: 28, borderRadius: '50%',
            background: '#ef4444', border: 'none', cursor: 'pointer',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
          }}
        >
          <XIcon />
        </button>
      </div>
    );
  }

  return (
    <div
      {...getRootProps()}
      style={{
        border: `2px dashed ${isDragActive ? '#6366f1' : '#d1d5db'}`,
        borderRadius: 16,
        padding: '3rem 2rem',
        textAlign: 'center',
        cursor: 'pointer',
        background: isDragActive ? '#f0f0ff' : '#fafafa',
        transition: 'all 0.2s',
        minHeight: 220,
        display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', gap: 12,
      }}
    >
      <input {...getInputProps()} />
      <div style={{
        width: 64, height: 64, borderRadius: '50%',
        background: 'rgba(99,102,241,0.1)',
        display: 'flex', alignItems: 'center', justifyContent: 'center',
      }}>
        <UploadIcon />
      </div>
      <div>
        <p style={{ margin: 0, fontWeight: 600, fontSize: 15, color: '#111' }}>
          {isDragActive ? 'Drop image here...' : 'Upload Image for Analysis'}
        </p>
        <p style={{ margin: '4px 0 12px', fontSize: 13, color: '#888' }}>
          Drag and drop or click to browse
        </p>
        <button
          onClick={e => e.stopPropagation()}
          style={{
            display: 'inline-flex', alignItems: 'center', gap: 6,
            padding: '7px 18px', borderRadius: 8, border: '1.5px solid #d1d5db',
            background: 'white', cursor: 'pointer', fontSize: 13, fontWeight: 500, color: '#333',
          }}
        >
          <ImageIcon /> Select Image
        </button>
      </div>
      <p style={{ margin: 0, fontSize: 12, color: '#aaa' }}>Supports JPG, PNG, WEBP (max 10MB)</p>
    </div>
  );
};

// ─── ModelSelector Component ─────────────────────────────────────────────────
const ModelSelector = ({ models, activeModel, onModelSwitch, switching }) => {
  const [isOpen, setIsOpen] = useState(false);
  const dropdownRef = useRef(null);

  useEffect(() => {
    const handler = (e) => {
      if (dropdownRef.current && !dropdownRef.current.contains(e.target)) setIsOpen(false);
    };
    document.addEventListener('mousedown', handler);
    return () => document.removeEventListener('mousedown', handler);
  }, []);

  const activeModelObj = models.find(m => m.name === activeModel);

  const modelDisplayNames = {
    cnn: 'Baseline CNN',
    resnet50: 'ResNet50',
    efficientnet: 'EfficientNet-B0',
  };
  const modelDescriptions = {
    cnn: 'Custom convolutional neural network',
    resnet50: 'Transfer learning - 50 layers',
    efficientnet: 'Efficient scaling architecture',
  };

  return (
    <div ref={dropdownRef} style={{ position: 'relative' }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 6 }}>
        <CpuIcon />
        <span style={{ fontSize: 13, fontWeight: 600, color: '#444' }}>Select Model</span>
      </div>
      <button
        onClick={() => !switching && setIsOpen(o => !o)}
        disabled={switching}
        style={{
          width: '100%', display: 'flex', alignItems: 'center', justifyContent: 'space-between',
          padding: '10px 14px', borderRadius: 10, border: '1.5px solid #e5e7eb',
          background: 'white', cursor: switching ? 'not-allowed' : 'pointer',
          opacity: switching ? 0.6 : 1, transition: 'border-color 0.2s',
        }}
      >
        <div style={{ textAlign: 'left' }}>
          <p style={{ margin: 0, fontSize: 14, fontWeight: 600, color: '#111' }}>
            {modelDisplayNames[activeModel] || activeModel || 'Select Model'}
          </p>
          <p style={{ margin: 0, fontSize: 12, color: '#888' }}>
            {modelDescriptions[activeModel] || ''}
          </p>
        </div>
        <ChevronDownIcon flipped={isOpen} />
      </button>

      {isOpen && (
        <div style={{
          position: 'absolute', top: '100%', left: 0, right: 0, zIndex: 50, marginTop: 4,
          background: 'white', borderRadius: 10, border: '1.5px solid #e5e7eb',
          boxShadow: '0 8px 24px rgba(0,0,0,0.1)', overflow: 'hidden',
        }}>
          {models.map(model => (
            <button
              key={model.name}
              onClick={() => { onModelSwitch(model.name); setIsOpen(false); }}
              style={{
                width: '100%', display: 'flex', alignItems: 'center', justifyContent: 'space-between',
                padding: '10px 14px', border: 'none', cursor: 'pointer', textAlign: 'left',
                background: model.name === activeModel ? '#f5f5ff' : 'white',
                borderBottom: '1px solid #f3f4f6', transition: 'background 0.15s',
              }}
            >
              <div>
                <p style={{ margin: 0, fontSize: 14, fontWeight: 500, color: '#111' }}>
                  {modelDisplayNames[model.name] || model.name}
                </p>
                <p style={{ margin: 0, fontSize: 12, color: '#888' }}>
                  {modelDescriptions[model.name] || model.description || ''}
                </p>
              </div>
              {model.name === activeModel && <CheckIcon />}
            </button>
          ))}
        </div>
      )}
    </div>
  );
};

// ─── PredictionResult Component ──────────────────────────────────────────────
const PredictionResult = ({ result, imagePreview }) => {
  const [activeTab, setActiveTab] = useState('overlay');
  const isFake = result.prediction === 'FAKE';

  const modelDisplayNames = {
    cnn: 'Baseline CNN',
    resnet50: 'ResNet50',
    efficientnet: 'EfficientNet-B0',
  };

  const confidence = result.confidence ?? 0;
  const confPct = (confidence * 100).toFixed(2);

  const heatmapUrl = result.heatmap_path ? `http://localhost:8000${result.heatmap_path}` : null;
  const overlayUrl = result.overlay_path ? `http://localhost:8000${result.overlay_path}` : null;
  console.log("DEBUG:", {
    heatmapUrl,
    overlayUrl,
    activeTab
  });
  const tabStyle = (active) => ({
    flex: 1, padding: '8px 0', border: 'none', cursor: 'pointer',
    background: active ? 'white' : 'transparent', borderRadius: 8,
    fontSize: 13, fontWeight: active ? 600 : 400,
    color: active ? '#111' : '#888',
    boxShadow: active ? '0 1px 4px rgba(0,0,0,0.08)' : 'none',
    transition: 'all 0.2s',
  });

  const getTabImage = () => {
    if (activeTab === 'original') return imagePreview;
    if (activeTab === 'heatmap') return heatmapUrl;
    if (activeTab === 'overlay') return overlayUrl;
    return imagePreview;
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {/* Main Result Card */}
      <div style={{
        background: 'white', borderRadius: 16,
        border: `2px solid ${isFake ? '#fecaca' : '#bbf7d0'}`,
        padding: '20px 24px',
      }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 20 }}>
          <span style={{ fontSize: 16, fontWeight: 600, color: '#111' }}>Prediction Result</span>
          <span style={{
            padding: '6px 14px', borderRadius: 20, fontSize: 13, fontWeight: 600,
            background: isFake ? '#ef4444' : '#22c55e', color: 'white',
            display: 'flex', alignItems: 'center', gap: 6,
          }}>
            {isFake ? '✗ AI-GENERATED' : '✓ REAL IMAGE'}
          </span>
        </div>

        {/* Confidence */}
        <div style={{ marginBottom: 20 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6 }}>
            <span style={{ fontSize: 14, color: '#555', fontWeight: 500 }}>Confidence Score</span>
            <span style={{ fontSize: 16, fontWeight: 700, color: '#111' }}>{confPct}%</span>
          </div>
          <div style={{ height: 8, borderRadius: 8, background: '#f0f0f0', overflow: 'hidden' }}>
            <div style={{
              height: '100%', width: `${confPct}%`,
              background: isFake ? '#ef4444' : '#22c55e',
              borderRadius: 8, transition: 'width 0.6s ease',
            }} />
          </div>
        </div>

        {/* Class probabilities */}
        {result.class_probabilities && (
          <div style={{ display: 'flex', gap: 16, marginBottom: 20 }}>
            <div style={{ flex: 1 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
                <span style={{ fontSize: 12, color: '#22c55e', fontWeight: 600 }}>REAL</span>
                <span style={{ fontSize: 12, fontWeight: 600, color: '#333' }}>
                  {(result.class_probabilities.REAL * 100).toFixed(1)}%
                </span>
              </div>
              <div style={{ height: 4, borderRadius: 4, background: '#f0f0f0' }}>
                <div style={{
                  height: '100%', width: `${result.class_probabilities.REAL * 100}%`,
                  background: '#22c55e', borderRadius: 4,
                }} />
              </div>
            </div>
            <div style={{ flex: 1 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
                <span style={{ fontSize: 12, color: '#ef4444', fontWeight: 600 }}>FAKE</span>
                <span style={{ fontSize: 12, fontWeight: 600, color: '#333' }}>
                  {(result.class_probabilities.FAKE * 100).toFixed(1)}%
                </span>
              </div>
              <div style={{ height: 4, borderRadius: 4, background: '#f0f0f0' }}>
                <div style={{
                  height: '100%', width: `${result.class_probabilities.FAKE * 100}%`,
                  background: '#ef4444', borderRadius: 4,
                }} />
              </div>
            </div>
          </div>
        )}

        {/* Model info + processing time */}
        <div style={{ display: 'flex', gap: 24, paddingTop: 16, borderTop: '1px solid #f3f4f6' }}>
          <div>
            <p style={{ margin: 0, fontSize: 11, color: '#aaa', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Model Used</p>
            <p style={{ margin: '3px 0 0', fontSize: 14, fontWeight: 600, color: '#111' }}>
              {modelDisplayNames[result.model_version] || result.model_version?.toUpperCase() || 'Unknown'}
            </p>
          </div>
          <div>
            <p style={{ margin: 0, fontSize: 11, color: '#aaa', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Processing Time</p>
            <p style={{ margin: '3px 0 0', fontSize: 14, fontWeight: 600, color: '#111', display: 'flex', alignItems: 'center', gap: 4 }}>
              <ClockIcon /> {result.processing_time_ms?.toFixed(0) ?? '—'}ms
            </p>
          </div>
        </div>
      </div>

      {/* Heatmap Card */}
      {(heatmapUrl || overlayUrl)&& (
        <div style={{ background: 'white', borderRadius: 16, border: '1.5px solid #e5e7eb', padding: '20px 24px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
            <EyeIcon />
            <span style={{ fontSize: 15, fontWeight: 600, color: '#6366f1' }}>Grad-CAM Explainability Heatmap</span>
          </div>
          <p style={{ margin: '0 0 16px', fontSize: 13, color: '#888' }}>
            Visual explanation highlighting regions influencing the classification decision
          </p>

          {/* Tabs */}
          <div style={{
            display: 'flex', gap: 4, background: '#f3f4f6',
            borderRadius: 10, padding: 4, marginBottom: 16,
          }}>
            {['original', 'heatmap', 'overlay'].filter(t => t !== 'overlay').concat(['overlay']).map(tab => (
              <button
                key={tab}
                onClick={() => setActiveTab(tab)}
                style={tabStyle(activeTab === tab)}
              >
                {tab.charAt(0).toUpperCase() + tab.slice(1)}
              </button>
            ))}
          </div>

          {/* Image display */}
          <div style={{ borderRadius: 12, overflow: 'hidden', background: '#111' }}>
            <img
              src={getTabImage()}
              alt={activeTab}
              style={{ width: '100%', display: 'block', maxHeight: 420, objectFit: 'contain' }}
            />
          </div>

          {/* Legend */}
          <div style={{ display: 'flex', alignItems: 'center', gap: 16, marginTop: 12 }}>
            <span style={{ fontSize: 12, color: '#888', fontWeight: 500 }}>Heatmap Interpretation:</span>
            {[
              { color: '#ef4444', label: 'High influence' },
              { color: '#f59e0b', label: 'Medium influence' },
              { color: '#93c5fd', label: 'Low influence' },
            ].map(item => (
              <span key={item.label} style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 12, color: '#555' }}>
                <span style={{ width: 12, height: 12, borderRadius: 3, background: item.color, display: 'inline-block' }} />
                {item.label}
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};

// ─── EmptyState Component ────────────────────────────────────────────────────
const EmptyState = () => (
  <div style={{
    background: 'white', borderRadius: 16, border: '1.5px solid #e5e7eb',
    display: 'flex', flexDirection: 'column', alignItems: 'center',
    justifyContent: 'center', minHeight: 360, padding: 40,
  }}>
    <AlertCircleIcon />
    <p style={{ margin: '12px 0 4px', fontSize: 16, fontWeight: 600, color: '#888' }}>No Analysis Yet</p>
    <p style={{ margin: 0, fontSize: 13, color: '#aaa' }}>Upload an image and click "Analyze Image" to get started</p>
  </div>
);

// ─── LoadingState Component ──────────────────────────────────────────────────
const LoadingState = () => (
  <div style={{
    background: 'white', borderRadius: 16, border: '1.5px solid #e5e7eb',
    display: 'flex', flexDirection: 'column', alignItems: 'center',
    justifyContent: 'center', minHeight: 360,
  }}>
    <div style={{
      width: 40, height: 40, borderRadius: '50%',
      border: '3px solid #e5e7eb', borderTopColor: '#6366f1',
      animation: 'spin 0.8s linear infinite',
    }} />
    <p style={{ marginTop: 16, fontSize: 14, color: '#888' }}>Analyzing image...</p>
    <style>{`@keyframes spin { to { transform: rotate(360deg); } }`}</style>
  </div>
);

// ─── Main Home Component ─────────────────────────────────────────────────────
const Home = () => {
  const [selectedImage, setSelectedImage] = useState(null);
  const [imagePreview, setImagePreview] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [models, setModels] = useState([]);
  const [activeModel, setActiveModel] = useState(null);
  const [switching, setSwitching] = useState(false);
  const [toast, setToast] = useState(null);

  useEffect(() => {
    const fetchData = async () => {
      try {
        const [modelsData, activeData] = await Promise.all([getAvailableModels(), getActiveModel()]);
        setModels(modelsData);
        setActiveModel(activeData.active_model);
      } catch (e) {
        console.error(e);
      }
    };
    fetchData();
  }, []);

  const showToast = (type, text) => {
    setToast({ type, text });
    setTimeout(() => setToast(null), 3000);
  };

  const handleImageSelect = (file, preview) => {
    setSelectedImage(file);
    setImagePreview(preview);
    setPrediction(null);
    setError(null);
  };

  const handleImageRemove = () => {
    setSelectedImage(null);
    setImagePreview(null);
    setPrediction(null);
    setError(null);
  };

  const handleModelSwitch = async (modelName) => {
    if (modelName === activeModel) return;
    setSwitching(true);
    try {
      const result = await switchModel(modelName);
      setActiveModel(result.active_model);
      setPrediction(null);
      showToast('success', `Switched to ${modelName.toUpperCase()}`);
    } catch {
      showToast('error', 'Failed to switch model');
    } finally {
      setSwitching(false);
    }
  };

  const handlePredict = async () => {
    if (!selectedImage) { setError('Please select an image first'); return; }
    setLoading(true);
    setError(null);
    try {
      const result = await predictImage(selectedImage);
      setPrediction(result);
    } catch (err) {
      setError(err.response?.data?.detail || 'Prediction failed. Please try again.');
    } finally {
      setLoading(false);
    }
  };

  const handleDownloadReport = () => {
    if (!prediction) return;
    const content = `AIGenDetect Analysis Report\n${'='.repeat(40)}\nPrediction: ${prediction.prediction}\nConfidence: ${(prediction.confidence * 100).toFixed(2)}%\nModel: ${prediction.model_version}\nProcessing Time: ${prediction.processing_time_ms?.toFixed(0)}ms\nFile: ${prediction.filename || 'N/A'}\nDate: ${new Date().toLocaleString()}`;
    const blob = new Blob([content], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url; a.download = 'aigendetect-report.txt'; a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div style={{ minHeight: '100vh', background: '#f0f2f8', fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif' }}>
      {/* Toast */}
      {toast && (
        <div style={{
          position: 'fixed', top: 76, right: 20, zIndex: 1000,
          padding: '12px 20px', borderRadius: 10, fontSize: 13, fontWeight: 500,
          background: toast.type === 'success' ? '#22c55e' : '#ef4444',
          color: 'white', boxShadow: '0 4px 12px rgba(0,0,0,0.15)',
          animation: 'fadeIn 0.2s ease',
        }}>
          {toast.text}
        </div>
      )}

      {/* Hero Header */}
      <div style={{ textAlign: 'center', padding: '40px 20px 32px' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 10, marginBottom: 8 }}>
          <SparkleIcon size={28} color="#6366f1" />
          <h1 style={{ margin: 0, fontSize: 32, fontWeight: 800, color: '#4f46e5', letterSpacing: '-0.5px' }}>AIGenDetect</h1>
        </div>
        <p style={{ margin: '0 0 4px', fontSize: 16, color: '#555', fontWeight: 400 }}>
          Explainable Detection of AI-Generated Images
        </p>
        <p style={{ margin: 0, fontSize: 13, color: '#aaa' }}>Multi-Model Framework with Grad-CAM Visualization</p>
      </div>

      {/* Main Content */}
      <div style={{
        maxWidth: 1200, margin: '0 auto', padding: '0 20px 48px',
        display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 24, alignItems: 'start',
      }}>
        {/* Left Column */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          {/* Upload Card */}
          <div style={{ background: 'white', borderRadius: 16, border: '1.5px solid #e5e7eb', padding: 20 }}>
            <ImageUpload
              onImageSelect={handleImageSelect}
              onImageRemove={handleImageRemove}
              previewUrl={imagePreview}
            />
          </div>

          {/* Model Selector Card */}
          <div style={{ background: 'white', borderRadius: 16, border: '1.5px solid #e5e7eb', padding: 20 }}>
            <ModelSelector
              models={models}
              activeModel={activeModel}
              onModelSwitch={handleModelSwitch}
              switching={switching}
            />
          </div>

          {/* Error */}
          {error && (
            <div style={{ padding: '12px 16px', borderRadius: 10, background: '#fef2f2', border: '1px solid #fecaca' }}>
              <p style={{ margin: 0, fontSize: 13, color: '#dc2626' }}>{error}</p>
            </div>
          )}

          {/* Analyze Button */}
          <button
            onClick={handlePredict}
            disabled={!selectedImage || loading}
            style={{
              width: '100%', padding: '14px', borderRadius: 12, border: 'none',
              background: selectedImage && !loading ? '#5b5bd6' : '#c7c7f0',
              color: 'white', fontSize: 15, fontWeight: 600, cursor: selectedImage && !loading ? 'pointer' : 'not-allowed',
              display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 8,
              transition: 'background 0.2s, transform 0.1s',
            }}
            onMouseDown={e => { if (selectedImage && !loading) e.currentTarget.style.transform = 'scale(0.98)'; }}
            onMouseUp={e => { e.currentTarget.style.transform = 'scale(1)'; }}
          >
            <SparkleIcon size={16} color="white" />
            {loading ? 'Analyzing...' : 'Analyze Image'}
          </button>

          {/* Download Report */}
          {prediction && (
            <button
              onClick={handleDownloadReport}
              style={{
                width: '100%', padding: '12px', borderRadius: 12,
                border: '1.5px solid #e5e7eb', background: 'white',
                fontSize: 14, fontWeight: 500, color: '#555', cursor: 'pointer',
                display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 8,
                transition: 'background 0.15s',
              }}
              onMouseEnter={e => e.currentTarget.style.background = '#f9f9f9'}
              onMouseLeave={e => e.currentTarget.style.background = 'white'}
            >
              <DownloadIcon /> Download Report
            </button>
          )}
        </div>

        {/* Right Column */}
        <div>
          {loading ? (
            <LoadingState />
          ) : prediction ? (
            <PredictionResult result={prediction} imagePreview={imagePreview} />
          ) : (
            <EmptyState />
          )}
        </div>
      </div>

      {/* Footer */}
      <div style={{ textAlign: 'center', padding: '0 0 24px', borderTop: '1px solid #e5e7eb', marginTop: 8 }}>
        <p style={{ margin: '16px 0 4px', fontSize: 12, color: '#aaa' }}>AIGenDetect - AI-Generated Image Detection System</p>
        <p style={{ margin: 0, fontSize: 12, color: '#bbb' }}>Deep Learning with Explainable AI • Grad-CAM Visualization</p>
      </div>

      <style>{`
        @keyframes fadeIn { from { opacity: 0; transform: translateY(-8px); } to { opacity: 1; transform: translateY(0); } }
        @media (max-width: 768px) {
          div[style*="grid-template-columns: 1fr 1fr"] { grid-template-columns: 1fr !important; }
        }
      `}</style>
    </div>
  );
};

export default Home;