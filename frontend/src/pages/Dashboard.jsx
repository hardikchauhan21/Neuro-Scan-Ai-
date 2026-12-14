import { motion } from 'framer-motion'
import {
  Brain, TrendingUp, Clock, Layers, Activity,
  Upload, BarChart3, Flame, History, ChevronRight,
  CheckCircle, AlertTriangle, ArrowUpRight
} from 'lucide-react'
import { useNavigate } from 'react-router-dom'
import { usePrediction } from '../context/PredictionContext'
import './Dashboard.css'

const fadeUp = (delay = 0) => ({
  initial: { opacity: 0, y: 24 },
  animate: { opacity: 1, y: 0 },
  transition: { duration: 0.5, delay }
})

const stats = [
  { label: 'Model Accuracy', value: '98.88%', icon: TrendingUp, color: '#10B981', bg: 'rgba(16,185,129,0.12)', delta: '+0.3%' },
  { label: 'Avg Inference',  value: '0.09s',  icon: Clock,      color: '#2563EB', bg: 'rgba(37,99,235,0.12)',  delta: 'Real-time' },
  { label: 'Architecture',   value: 'EfficientNet-B0', icon: Layers, color: '#8B5CF6', bg: 'rgba(139,92,246,0.12)', delta: 'PyTorch' },
  { label: 'Scan Types',     value: '2 Types', icon: Activity,   color: '#F59E0B', bg: 'rgba(245,158,11,0.12)',  delta: 'MRI · US' },
]

const quickActions = [
  { to: '/upload',    icon: Upload,   label: 'Upload Scan',    desc: 'Analyze a new medical scan', color: '#2563EB' },
  { to: '/analytics', icon: BarChart3, label: 'View Analytics', desc: 'Training metrics & performance', color: '#8B5CF6' },
  { to: '/gradcam',   icon: Flame,    label: 'GradCAM View',   desc: 'Explainable AI visualization', color: '#F59E0B' },
]

export default function Dashboard() {
  const navigate = useNavigate()
  const { history } = usePrediction()

  return (
    <div className="page-container dashboard-page">
      {/* Welcome banner */}
      <motion.div className="welcome-banner" {...fadeUp(0)}>
        <div className="welcome-content">
          <div className="welcome-icon">
            <Brain size={32} color="white" />
          </div>
          <div>
            <h1 className="welcome-title">AI Medical Tumor Detection System</h1>
            <p className="welcome-sub">
              Deep learning–powered diagnosis using EfficientNet-B0 for Brain MRI & Breast Ultrasound classification
            </p>
          </div>
        </div>
        <div className="welcome-badge">
          <div className="live-indicator">Live</div>
        </div>
      </motion.div>

      {/* Stats grid */}
      <div className="grid-4" style={{ marginBottom: 28 }}>
        {stats.map((s, i) => (
          <motion.div key={s.label} className="stat-card" {...fadeUp(0.1 + i * 0.07)}>
            <div className="stat-icon" style={{ background: s.bg }}>
              <s.icon size={22} color={s.color} />
            </div>
            <div>
              <div className="stat-value" style={{ color: s.color }}>{s.value}</div>
              <div className="stat-label">{s.label}</div>
              <div className="stat-delta">{s.delta}</div>
            </div>
          </motion.div>
        ))}
      </div>

      <div className="dashboard-bottom">
        {/* Quick actions */}
        <motion.div {...fadeUp(0.4)}>
          <div className="section-header">
            <h2 className="section-title">Quick Actions</h2>
          </div>
          <div className="quick-actions">
            {quickActions.map(({ to, icon: Icon, label, desc, color }) => (
              <button
                key={to}
                className="quick-action-card"
                onClick={() => navigate(to)}
                id={`quick-action-${label.toLowerCase().replace(/\s/g, '-')}`}
              >
                <div className="qa-icon" style={{ background: `${color}18`, color }}>
                  <Icon size={24} />
                </div>
                <div className="qa-text">
                  <span className="qa-label">{label}</span>
                  <span className="qa-desc">{desc}</span>
                </div>
                <ChevronRight size={16} className="qa-arrow" />
              </button>
            ))}
          </div>
        </motion.div>

        {/* Prediction history */}
        <motion.div {...fadeUp(0.5)}>
          <div className="section-header">
            <h2 className="section-title">
              <History size={18} />
              Recent Predictions
            </h2>
            {history.length > 0 && (
              <span className="badge badge-primary">{history.length}</span>
            )}
          </div>

          <div className="history-list">
            {history.length === 0 ? (
              <div className="history-empty">
                <Brain size={40} color="var(--text-muted)" />
                <p>No predictions yet. Upload a scan to get started.</p>
                <button className="btn btn-primary btn-sm" onClick={() => navigate('/upload')} id="start-upload-btn">
                  <Upload size={14} />
                  Upload Scan
                </button>
              </div>
            ) : (
              history.slice(0, 6).map((item) => (
                <div key={item.id} className="history-item" id={`history-item-${item.id}`}>
                  <div className="history-thumb">
                    {item.imagePreview && (
                      <img src={item.imagePreview} alt="scan" className="history-img" />
                    )}
                  </div>
                  <div className="history-info">
                    <span className="history-filename">{item.fileName || 'Unknown file'}</span>
                    <span className="history-time">
                      {new Date(item.timestamp).toLocaleTimeString()}
                    </span>
                  </div>
                  <div className={`history-result ${item.prediction === 'Tumor' ? 'tumor' : 'normal'}`}>
                    {item.prediction === 'Tumor'
                      ? <AlertTriangle size={14} />
                      : <CheckCircle size={14} />
                    }
                    <span>{item.prediction}</span>
                  </div>
                  <div className="history-conf">{(item.confidence * 100).toFixed(1)}%</div>
                  <button
                    className="btn btn-ghost btn-sm btn-icon"
                    onClick={() => navigate('/upload')}
                  >
                    <ArrowUpRight size={14} />
                  </button>
                </div>
              ))
            )}
          </div>
        </motion.div>
      </div>

      {/* Feature info bar */}
      <motion.div className="feature-bar" {...fadeUp(0.6)}>
        {[
          ['Brain MRI', 'Glioma classification', '#2563EB'],
          ['Breast Ultrasound', 'Benign / Malignant', '#10B981'],
          ['GradCAM', 'Explainable AI heatmaps', '#F59E0B'],
          ['PDF Reports', 'Downloadable diagnosis', '#8B5CF6'],
        ].map(([title, desc, color]) => (
          <div key={title} className="feature-item">
            <div className="feature-dot" style={{ background: color }} />
            <div>
              <div className="feature-title">{title}</div>
              <div className="feature-desc">{desc}</div>
            </div>
          </div>
        ))}
      </motion.div>
    </div>
  )
}
