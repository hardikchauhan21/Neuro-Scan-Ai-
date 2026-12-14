import { motion } from 'framer-motion'
import {
  Brain, Code2, Database, Cpu, BookOpen,
  Layers, Award, Target, Zap
} from 'lucide-react'
import './About.css'

const fadeUp = (delay = 0) => ({
  initial: { opacity: 0, y: 20 },
  animate: { opacity: 1, y: 0 },
  transition: { duration: 0.5, delay }
})

const techStack = [
  { name: 'PyTorch',         icon: '🔥', color: '#EF4444', desc: 'Deep learning framework' },
  { name: 'EfficientNet-B0', icon: '🧠', color: '#8B5CF6', desc: 'CNN architecture' },
  { name: 'GradCAM',         icon: '🔥', color: '#F59E0B', desc: 'Explainability tool' },
  { name: 'React.js',        icon: '⚛️', color: '#06B6D4', desc: 'Frontend framework' },
  { name: 'Flask / FastAPI', icon: '🐍', color: '#10B981', desc: 'Backend API' },
  { name: 'OpenCV',          icon: '📷', color: '#2563EB', desc: 'Image processing' },
]

const modelStats = [
  { label: 'Test Accuracy',   value: '98.88%',       icon: Target },
  { label: 'Dataset Size',    value: '~957+ Images',  icon: Database },
  { label: 'Model Params',    value: '5.3M',          icon: Layers },
  { label: 'Inference Time',  value: '~0.09s',        icon: Zap },
]

const datasets = [
  { name: 'Brain MRI Dataset', desc: 'Glioma, Meningioma, Pituitary tumor and Normal MRI scans sourced from Kaggle.', color: '#2563EB' },
  { name: 'Breast Ultrasound', desc: 'Benign, Malignant, and Normal breast ultrasound images for binary classification.', color: '#10B981' },
]

export default function About() {
  return (
    <div className="page-container about-page">
      {/* Hero */}
      <motion.div className="about-hero card" {...fadeUp(0)}>
        <div className="hero-left">
          <div className="hero-icon">
            <Brain size={40} color="white" />
          </div>
          <div>
            <h1 className="hero-title">Medical Tumor Detection</h1>
            <p className="hero-sub">
              An AI-powered diagnostic assistant for brain MRI and breast ultrasound classification
              using EfficientNet-B0 deep learning architecture with GradCAM explainability.
            </p>
            <div className="hero-badges">
              <span className="badge badge-primary">AI Decision-Support System</span>
              <span className="badge badge-success">PyTorch</span>
              <span className="badge badge-cyan">EfficientNet-B0</span>
            </div>
          </div>
        </div>

        <div className="hero-stat-col">
          {modelStats.map(({ label, value, icon: Icon }) => (
            <div key={label} className="hero-stat">
              <Icon size={16} color="var(--primary-light)" />
              <div>
                <div className="hero-stat-val">{value}</div>
                <div className="hero-stat-label">{label}</div>
              </div>
            </div>
          ))}
        </div>
      </motion.div>

      <div className="about-grid">
        {/* Tech stack */}
        <motion.div {...fadeUp(0.15)}>
          <div className="section-header">
            <h2 className="section-title"><Code2 size={18} />Tech Stack</h2>
          </div>
          <div className="tech-grid">
            {techStack.map(({ name, icon, color, desc }) => (
              <div key={name} className="tech-card card">
                <div className="tech-icon" style={{ fontSize: 28 }}>{icon}</div>
                <div className="tech-name" style={{ color }}>{name}</div>
                <div className="tech-desc">{desc}</div>
              </div>
            ))}
          </div>
        </motion.div>

        <div className="about-right-col">
          {/* Dataset */}
          <motion.div className="card" {...fadeUp(0.2)}>
            <div className="section-header" style={{ marginBottom: 20 }}>
              <h2 className="section-title"><Database size={18} />Datasets</h2>
            </div>
            {datasets.map(({ name, desc, color }) => (
              <div key={name} className="dataset-item">
                <div className="dataset-dot" style={{ background: color }} />
                <div>
                  <h4 className="dataset-name">{name}</h4>
                  <p className="dataset-desc">{desc}</p>
                </div>
              </div>
            ))}
          </motion.div>
        </div>
      </div>

      {/* Architecture */}
      <motion.div className="card arch-card" {...fadeUp(0.4)}>
        <div className="section-header" style={{ marginBottom: 20 }}>
          <h2 className="section-title"><Cpu size={18} />System Architecture</h2>
        </div>
        <div className="arch-flow">
          {[
            { icon: '🖼', label: 'Input Image',   sub: 'Brain MRI / Breast US',  color: '#06B6D4' },
            { icon: '⚙️', label: 'Preprocessing', sub: 'Resize · Normalize',     color: '#8B5CF6' },
            { icon: '🧠', label: 'EfficientNet',  sub: 'Feature Extraction',     color: '#2563EB' },
            { icon: '🔥', label: 'GradCAM',       sub: 'Explainability',         color: '#F59E0B' },
            { icon: '📊', label: 'Prediction',    sub: 'Normal / Tumor + Conf.',  color: '#10B981' },
          ].map(({ icon, label, sub, color }, i, arr) => (
            <div key={label} className="arch-step-wrap">
              <div className="arch-step" style={{ borderColor: color + '44' }}>
                <div className="arch-step-icon" style={{ fontSize: 28 }}>{icon}</div>
                <div className="arch-step-label" style={{ color }}>{label}</div>
                <div className="arch-step-sub">{sub}</div>
              </div>
              {i < arr.length - 1 && <div className="arch-arrow">→</div>}
            </div>
          ))}
        </div>
      </motion.div>

      {/* Model achievements */}
      <motion.div className="achievements-row" {...fadeUp(0.5)}>
        {[
          { icon: Award, title: '98.88% Accuracy', desc: 'Achieved on held-out test set', color: '#10B981' },
          { icon: Target, title: 'Binary Classification', desc: 'Normal vs Tumor detection', color: '#2563EB' },
          { icon: Zap, title: 'Real-time Inference', desc: '~90ms per scan prediction', color: '#F59E0B' },
          { icon: BookOpen, title: 'Explainable AI', desc: 'GradCAM heatmap visualization', color: '#8B5CF6' },
        ].map(({ icon: Icon, title, desc, color }) => (
          <div key={title} className="achievement-card card">
            <div className="achievement-icon" style={{ background: color + '18', color }}>
              <Icon size={22} />
            </div>
            <h4 className="achievement-title">{title}</h4>
            <p className="achievement-desc">{desc}</p>
          </div>
        ))}
      </motion.div>

    </div>
  )
}
