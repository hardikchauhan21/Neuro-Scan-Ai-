import { Brain, Cpu, Database, ShieldAlert } from 'lucide-react'
import { percent } from '../api'
import { useModelInfo } from '../context/ModelInfoContext'
import './About.css'

const datasets = [
  { name: 'BRISC 2025', desc: 'Brain MRI: glioma, meningioma, pituitary tumor and no tumor.', color: '#2563EB' },
  { name: 'BUSI', desc: 'Breast ultrasound: benign, malignant and normal.', color: '#10B981' },
  { name: 'TCGA-LGG', desc: 'Brain MRI of 110 glioma patients from 5 hospitals.', color: '#7C3AED' },
  { name: 'IXI', desc: 'Brain MRI of 100 healthy adults.', color: '#D97706' },
  { name: 'BUS-BRA', desc: 'Breast ultrasound of 1,064 patients from 4 scanners.', color: '#DB2777' },
]

const steps = [
  ['Read', 'PNG, JPG or NIfTI'],
  ['Guard', 'Refuse pictures that are not scans'],
  ['EfficientNet-B0', 'Normal or tumor'],
  ['Grad-CAM', 'Where it looked'],
  ['Review rule', 'Unsure below 90%'],
]

const limits = [
  'It is a student research project, not a medical device, and it has never been tested in a clinic.',
  'It works less well on scans from hospitals and scanners it has not learned from. See Model results.',
  'When it suspects a tumor, the model draws its own outline. The outline can be wrong, and a heatmap is not an outline.',
  'Upload public or anonymised scans only. Files are not kept after the answer.',
]

export default function About() {
  const { evaluation } = useModelInfo()
  const test = evaluation?.test

  return (
    <div className="page-container about-page">
      <div className="about-hero card">
        <div className="hero-left">
          <div className="hero-icon"><Brain size={40} color="white" /></div>
          <div>
            <h1 className="hero-title">NeuroScan AI</h1>
            <p className="hero-sub">
              A tumor screening demo for brain MRI and breast ultrasound. It says what it sees, how sure
              it is and where it looked, and it says so when it cannot judge a picture.
            </p>
          </div>
        </div>
        <div className="hero-stat-col">
          {[
            ['Test accuracy, brain', percent(test?.brain.accuracy)],
            ['Test accuracy, breast', percent(test?.breast.accuracy)],
            ['Test scans', test?.all.n ?? '–'],
          ].map(([label, value]) => (
            <div key={label} className="hero-stat">
              <div>
                <div className="hero-stat-val">{value}</div>
                <div className="hero-stat-label">{label}</div>
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="card arch-card">
        <h2 className="section-title" style={{ marginBottom: 20 }}><Cpu size={18} />How a scan is handled</h2>
        <div className="arch-flow">
          {steps.map(([label, sub], i) => (
            <div key={label} className="arch-step-wrap">
              <div className="arch-step">
                <div className="arch-step-label">{label}</div>
                <div className="arch-step-sub">{sub}</div>
              </div>
              {i < steps.length - 1 && <div className="arch-arrow">→</div>}
            </div>
          ))}
        </div>
      </div>

      <div className="about-pair">
        <div className="card">
          <h2 className="section-title" style={{ marginBottom: 20 }}><Database size={18} />Datasets</h2>
          {datasets.map(({ name, desc, color }) => (
            <div key={name} className="dataset-item">
              <div className="dataset-dot" style={{ background: color }} />
              <div>
                <h3 className="dataset-name">{name}</h3>
                <p className="dataset-desc">{desc}</p>
              </div>
            </div>
          ))}
        </div>
        <div className="card">
          <h2 className="section-title" style={{ marginBottom: 20 }}><ShieldAlert size={18} />Limits</h2>
          <ul className="limits">{limits.map((text) => <li key={text}>{text}</li>)}</ul>
        </div>
      </div>
    </div>
  )
}
