import { motion } from 'framer-motion'
import { Upload, Flame, Info, Cpu, Eye, Layers } from 'lucide-react'
import { useNavigate } from 'react-router-dom'
import { percent } from '../api'
import { useModelInfo } from '../context/ModelInfoContext'
import { usePrediction } from '../context/PredictionContext'
import GradCAMCard from '../components/GradCAMCard'
import './GradCAM.css'

const fadeUp = (delay = 0) => ({
  initial: { opacity: 0, y: 20 },
  animate: { opacity: 1, y: 0 },
  transition: { duration: 0.5, delay }
})

const steps = [
  { icon: Cpu,    title: 'Forward Pass',    desc: 'Image is forward-propagated through EfficientNet-B0 to generate class predictions.' },
  { icon: Layers, title: 'Gradient Flow',   desc: 'Each of the last 1,280 feature maps gets a weight: how much it raises the class score.' },
  { icon: Eye,    title: 'Heatmap Fusion',  desc: 'The weighted feature maps are summed, ReLU-activated and upsampled to image size.' },
  { icon: Flame,  title: 'Visualization',   desc: 'The heatmap is overlaid on the original image from blue (low) to red (high).' },
]

export default function GradCAM() {
  const navigate = useNavigate()
  const { currentPrediction } = usePrediction()
  const { evaluation } = useModelInfo()

  return (
    <div className="page-container gradcam-page">
      <motion.div {...fadeUp(0)}>
        <h1 className="page-title">GradCAM Visualization</h1>
        <p className="page-subtitle">Gradient-weighted Class Activation Mapping — which parts of the scan raised the score</p>
      </motion.div>

      {/* Info banner */}
      <motion.div className="gradcam-info-banner" {...fadeUp(0.1)}>
        <div className="info-icon">
          <Info size={20} color="white" />
        </div>
        <div>
          <h4 className="info-title">What is Grad-CAM?</h4>
          <p className="info-text">
            Gradient-weighted Class Activation Mapping (Grad-CAM) uses the gradients of the
            classification score with respect to the final convolutional feature map to highlight
            the regions most important for the prediction. <strong style={{color:'var(--cyan-light)'}}>Red/warm areas</strong> raised
            the score most. Checked against doctor-drawn outlines, the hottest point falls inside the tumor for{' '}
            {percent(evaluation?.gradcam?.brain.hottest_pixel_in_tumor, 0)} of brain scans and{' '}
            {percent(evaluation?.gradcam?.breast.hottest_pixel_in_tumor, 0)} of breast scans, so do not read it
            as a tumor outline.
          </p>
        </div>
      </motion.div>

      {/* Visualization */}
      {currentPrediction ? (
        <motion.div {...fadeUp(0.2)}>
          <div className="section-header">
            <h2 className="section-title">
              <Flame size={18} />
              Latest Scan Analysis
            </h2>
            <div className={`badge ${currentPrediction.prediction === 'Tumor' ? 'badge-danger' : 'badge-success'}`}>
              {currentPrediction.prediction}
            </div>
          </div>
          <GradCAMCard
            originalImage={currentPrediction.imagePreview}
            gradcamImage={currentPrediction.gradcamImage}
                    outlineImage={currentPrediction.outlineImage}
                    outlineShare={currentPrediction.outlineShare}
          />
        </motion.div>
      ) : (
        <motion.div className="gradcam-no-scan" {...fadeUp(0.2)}>
          <Flame size={56} color="var(--warning)" />
          <h3>No Scan Analyzed Yet</h3>
          <p>Upload and analyze a scan first to see the GradCAM heatmap here.</p>
          <button className="btn btn-primary" onClick={() => navigate('/upload')} id="go-to-upload-btn">
            <Upload size={16} />
            Upload Scan
          </button>
        </motion.div>
      )}

      {/* How it works */}
      <motion.div {...fadeUp(0.3)}>
        <div className="section-header">
          <h2 className="section-title">How It Works</h2>
        </div>
        <div className="steps-grid">
          {steps.map(({ icon: Icon, title, desc }, i) => (
            <motion.div
              key={title}
              className="step-card card"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.35 + i * 0.08 }}
            >
              <div className="step-number">{String(i + 1).padStart(2, '0')}</div>
              <div className="step-icon-wrap">
                <Icon size={22} color="var(--warning-light)" />
              </div>
              <h4 className="step-title">{title}</h4>
              <p className="step-desc">{desc}</p>
            </motion.div>
          ))}
        </div>
      </motion.div>

      {/* Color legend */}
      <motion.div className="card color-legend-card" {...fadeUp(0.5)}>
        <h4 className="chart-title" style={{ marginBottom: 16 }}>Color Activation Scale</h4>
        <div className="color-scale-wrap">
          <div className="color-scale-bar" />
          <div className="color-scale-labels">
            {['Cold — Low Activation', 'Warm — Medium', 'Hot — High Activation'].map(l => (
              <span key={l}>{l}</span>
            ))}
          </div>
        </div>
        <div className="color-scale-samples">
          {[
            { color: '#2563EB', label: 'Very low' },
            { color: '#06B6D4', label: 'Low' },
            { color: '#10B981', label: 'Medium' },
            { color: '#F59E0B', label: 'High' },
            { color: '#EF4444', label: 'Highest' },
          ].map(({ color, label }) => (
            <div key={label} className="color-sample">
              <div className="color-dot" style={{ background: color, boxShadow: `0 0 10px ${color}` }} />
              <span>{label}</span>
            </div>
          ))}
        </div>
      </motion.div>
    </div>
  )
}
