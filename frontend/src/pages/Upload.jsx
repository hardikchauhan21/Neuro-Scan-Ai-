import { lazy, Suspense, useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Upload as UploadIcon, CheckCircle, AlertTriangle, Flame } from 'lucide-react'
import UploadCard from '../components/UploadCard'
import PredictionCard from '../components/PredictionCard'
import GradCAMCard from '../components/GradCAMCard'
import './Upload.css'

const ProbabilityChart = lazy(() => import('../components/ProbabilityChart'))

export default function Upload() {
  const [result, setResult] = useState(null)

  return (
    <div className="page-container upload-page">
      <motion.div
        className="page-header-row"
        initial={{ opacity: 0, y: -16 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.4 }}
      >
        <div>
          <h1 className="page-title">Upload & Analyze Scan</h1>
          <p className="page-subtitle">Upload a Brain MRI or Breast Ultrasound image to see what the model says and where it looked</p>
        </div>
        <div className="upload-hint-badges">
          <span className="badge badge-primary">Brain MRI</span>
          <span className="badge badge-cyan">Breast Ultrasound</span>
        </div>
      </motion.div>

      <div className="upload-layout">
        {/* Left: Upload */}
        <motion.div
          className="upload-panel"
          initial={{ opacity: 0, x: -24 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.5, delay: 0.1 }}
        >
          <div className="card">
            <div className="section-header" style={{ marginBottom: 20 }}>
              <h2 className="section-title">
                <UploadIcon size={18} />
                Upload Image
              </h2>
            </div>
            <UploadCard onResult={setResult} />
          </div>

          {/* Tips card */}
          <div className="card tips-card">
            <h4 className="tips-title">Upload guidelines</h4>
            <ul className="tips-list">
              <li>Supported: Brain MRI (axial/coronal) and Breast Ultrasound</li>
              <li>Formats: PNG, JPG, or a 3D NIfTI volume (.nii, .nii.gz)</li>
              <li>Recommended resolution: 224 × 224 or higher</li>
              <li>Pictures that do not look like these scans are refused</li>
              <li>Use public or anonymised scans only</li>
            </ul>
          </div>
        </motion.div>

        {/* Right: Results */}
        <div className="results-panel">
          <AnimatePresence mode="wait">
            {!result ? (
              <motion.div
                key="placeholder"
                className="results-placeholder"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
              >
                <div className="placeholder-icon">
                  <UploadIcon size={48} color="var(--text-muted)" />
                </div>
                <h3>Awaiting Scan Upload</h3>
                <p>Upload a medical scan on the left to see the model output here.</p>

                <div className="placeholder-steps">
                  {['Upload image', 'Click Analyze Image', 'View prediction & GradCAM'].map((step, i) => (
                    <div key={step} className="placeholder-step">
                      <div className="step-num">{i + 1}</div>
                      <span>{step}</span>
                    </div>
                  ))}
                </div>
              </motion.div>
            ) : (
              <motion.div
                key="results"
                className="results-content"
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0 }}
              >
                {/* Prediction */}
                <div className="section-header">
                  <h2 className="section-title">
                    {result.prediction === 'Tumor' || result.needsReview ? <AlertTriangle size={18} /> : <CheckCircle size={18} />}
                    Model output
                  </h2>
                </div>
                <PredictionCard result={result} />

                {/* Probability chart */}
                <div style={{ marginTop: 20 }}>
                  <Suspense fallback={null}>
                    <ProbabilityChart normalProb={result.normalProb} tumorProb={result.tumorProb} />
                  </Suspense>
                </div>

                {/* GradCAM */}
                <div style={{ marginTop: 20 }}>
                  <div className="section-header">
                    <h2 className="section-title">
                      <Flame size={18} />
                      Where the networks looked
                    </h2>
                  </div>
                  <GradCAMCard
                    originalImage={result.imagePreview}
                    gradcamImage={result.gradcamImage}
                    outlineImage={result.outlineImage}
                    outlineShare={result.outlineShare}
                  />
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </div>
    </div>
  )
}
