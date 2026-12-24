import { motion } from 'framer-motion'
import { CheckCircle, AlertTriangle, TrendingUp, Clock, Cpu, Download } from 'lucide-react'
import { useRef } from 'react'
import { percent } from '../api'
import { useModelInfo } from '../context/ModelInfoContext'
import './PredictionCard.css'

export default function PredictionCard({ result }) {
  const { prediction, confidence, normalProb, tumorProb, inferenceTime, fileName, organ, needsReview, networksDisagree, requestId } = result
  const { evaluation } = useModelInfo()
  const measured = evaluation?.test?.[organ]
  const organName = organ === 'brain' ? 'Brain MRI' : 'Breast ultrasound'
  const isTumor = prediction === 'Tumor'
  const tone = needsReview ? 'review' : isTumor ? 'tumor' : 'normal'
  const cardRef = useRef()

  const downloadReport = async () => {
    const { default: jsPDF } = await import('jspdf')
    const doc = new jsPDF()

    doc.setFillColor(11, 17, 32)
    doc.rect(0, 0, 210, 297, 'F')

    doc.setTextColor(37, 99, 235)
    doc.setFontSize(22)
    doc.setFont(undefined, 'bold')
    doc.text('NeuroScan AI - Prediction Report', 20, 30)

    doc.setDrawColor(37, 99, 235)
    doc.line(20, 35, 190, 35)

    doc.setTextColor(255, 255, 255)
    doc.setFontSize(12)
    doc.setFont(undefined, 'normal')

    const rows = [
      ['File Name',       fileName || 'Unknown'],
      ['Date',            new Date().toLocaleString()],
      ['Model output',    needsReview ? `${prediction} (needs review)` : prediction],
      ['Scan type',       organName],
      ['Confidence',      `${(confidence * 100).toFixed(2)}%`],
      ['Normal Prob.',    `${(normalProb * 100).toFixed(2)}%`],
      ['Tumor Prob.',     `${(tumorProb * 100).toFixed(2)}%`],
      ['Inference Time',  `${inferenceTime}s`],
      ['Model',           'EfficientNet-B0'],
      ['Framework',       'PyTorch'],
      ['Input Size',      '224 x 224'],
      ['Request ID',      requestId],
    ]

    let y = 50
    rows.forEach(([label, value]) => {
      doc.setTextColor(156, 163, 175)
      doc.text(label + ':', 20, y)
      doc.setTextColor(249, 250, 251)
      doc.text(value, 90, y)
      y += 10
    })

    doc.setTextColor(100, 116, 139)
    doc.setFontSize(10)
    doc.text('This report is for educational and research purposes only.', 20, 270)
    doc.text('Not a substitute for professional medical diagnosis.', 20, 278)

    doc.save(`NeuroscanAI_Report_${Date.now()}.pdf`)
  }

  return (
    <motion.div
      ref={cardRef}
      className={`prediction-card ${tone}`}
      initial={{ opacity: 0, y: 24 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5 }}
      id="prediction-result-card"
    >
      {/* Header diagnosis */}
      <div className="diagnosis-header">
        <motion.div
          className={`diagnosis-icon ${tone}`}
          initial={{ scale: 0 }}
          animate={{ scale: 1 }}
          transition={{ type: 'spring', stiffness: 400, damping: 20, delay: 0.2 }}
        >
          {isTumor || needsReview ? <AlertTriangle size={32} /> : <CheckCircle size={32} />}
        </motion.div>

        <div className="diagnosis-info">
          <h2 className={`diagnosis-label ${tone}`}>
            {needsReview ? `Not sure, leaning ${prediction.toLowerCase()}` : isTumor ? 'Signs of a tumor' : 'No signs of a tumor'}
          </h2>
          <p className="diagnosis-sub">
            {needsReview
              ? `${networksDisagree ? 'The two networks disagree.' : 'The model is less than 90% confident.'} Treat this as unanswered.`
              : 'Model output only. A doctor must confirm it.'}
          </p>
          <span className={`badge ${needsReview ? 'badge-warning' : 'badge-cyan'}`} style={{ marginTop: 6, display: 'inline-flex' }}>
            {needsReview ? `${organName} · needs review` : organName}
          </span>
        </div>

        <div className="confidence-ring-wrap">
          <svg width="80" height="80" viewBox="0 0 80 80">
            <circle cx="40" cy="40" r="34" fill="none" stroke="rgba(255,255,255,0.06)" strokeWidth="8" />
            <motion.circle
              cx="40" cy="40" r="34"
              fill="none"
              stroke={{ tumor: '#EF4444', normal: '#10B981', review: '#F59E0B' }[tone]}
              strokeWidth="8"
              strokeLinecap="round"
              strokeDasharray={`${2 * Math.PI * 34}`}
              initial={{ strokeDashoffset: 2 * Math.PI * 34 }}
              animate={{ strokeDashoffset: 2 * Math.PI * 34 * (1 - confidence) }}
              transition={{ duration: 1.2, delay: 0.3, ease: 'easeOut' }}
              transform="rotate(-90 40 40)"
            />
            <text x="40" y="40" textAnchor="middle" dominantBaseline="middle" fill="currentColor" fontSize="13" fontWeight="700" fontFamily="Outfit, sans-serif">
              {(confidence * 100).toFixed(0)}%
            </text>
          </svg>
          <span className="confidence-label">Confidence</span>
        </div>
      </div>

      <div className="divider" />

      {/* Probability bars */}
      <div className="prob-section">
        <h4 className="prob-title">Class Probabilities</h4>

        <div className="progress-container progress-success" style={{ marginBottom: 16 }}>
          <div className="progress-header">
            <span className="progress-label">Normal</span>
            <span className="progress-value">{(normalProb * 100).toFixed(2)}%</span>
          </div>
          <div className="progress-track">
            <motion.div
              className="progress-fill"
              style={{ background: 'linear-gradient(90deg, #10B981, #34D399)', width: 0 }}
              animate={{ width: `${normalProb * 100}%` }}
              transition={{ duration: 1.1, delay: 0.4, ease: [0.34, 1.56, 0.64, 1] }}
            />
          </div>
        </div>

        <div className="progress-container progress-danger">
          <div className="progress-header">
            <span className="progress-label">Tumor</span>
            <span className="progress-value">{(tumorProb * 100).toFixed(2)}%</span>
          </div>
          <div className="progress-track">
            <motion.div
              className="progress-fill"
              style={{ background: 'linear-gradient(90deg, #EF4444, #F87171)', width: 0 }}
              animate={{ width: `${tumorProb * 100}%` }}
              transition={{ duration: 1.1, delay: 0.5, ease: [0.34, 1.56, 0.64, 1] }}
            />
          </div>
        </div>
      </div>

      <div className="divider" />

      {/* Model stats */}
      <div className="model-stats">
        <div className="model-stat">
          <Cpu size={16} className="stat-icon-sm" />
          <span className="model-stat-label">Model</span>
          <span className="model-stat-value">EfficientNet-B0</span>
        </div>
        <div className="model-stat">
          <TrendingUp size={16} className="stat-icon-sm" />
          <span className="model-stat-label">{organName} accuracy</span>
          <span className="model-stat-value">{percent(measured?.accuracy)}</span>
        </div>
        <div className="model-stat">
          <Clock size={16} className="stat-icon-sm" />
          <span className="model-stat-label">Inference</span>
          <span className="model-stat-value">{inferenceTime}s</span>
        </div>
      </div>

      <div className="divider" />

      {/* Download */}
      <button className="btn btn-outline w-full" onClick={downloadReport} id="download-report-btn">
        <Download size={16} />
        Download PDF Report
      </button>
    </motion.div>
  )
}
