import { useCallback, useState } from 'react'
import { useDropzone } from 'react-dropzone'
import { motion, AnimatePresence } from 'framer-motion'
import { Upload, Image, X, Loader2, Zap, AlertCircle, Brain } from 'lucide-react'
import { usePrediction } from '../context/PredictionContext'
import './UploadCard.css'

const API_BASE = window.location.port !== '5001' ? 'http://localhost:5001' : ''

export default function UploadCard({ onResult }) {
  const [preview, setPreview] = useState(null)
  const [file, setFile] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const { addPrediction } = usePrediction()

  const onDrop = useCallback((acceptedFiles) => {
    const f = acceptedFiles[0]
    if (!f) return
    setFile(f)
    setError(null)
    
    if (f.name.endsWith('.nii') || f.name.endsWith('.nii.gz')) {
      setPreview('nifti-placeholder')
    } else {
      const reader = new FileReader()
      reader.onload = (e) => setPreview(e.target.result)
      reader.readAsDataURL(f)
    }
  }, [])

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'image/*': ['.png', '.jpg', '.jpeg'],
      'application/octet-stream': ['.nii', '.nii.gz'],
      'application/x-nii': ['.nii'],
      'application/gzip': ['.nii.gz']
    },
    maxFiles: 1,
  })

  const handleAnalyze = async () => {
    if (!file) return
    setLoading(true)
    setError(null)

    try {
      const formData = new FormData()
      formData.append('image', file)

      const res = await fetch(`${API_BASE}/predict`, {
        method: 'POST',
        body: formData,
      })

      if (!res.ok) {
        let detail = `Prediction failed (error ${res.status}).`
        try {
          const body = await res.json()
          if (body && body.detail) detail = body.detail
        } catch { /* response was not JSON */ }
        throw new Error(detail)
      }

      const data = await res.json()
      const result = {
        prediction: data.prediction,
        confidence: data.confidence,
        normalProb: data.normal_prob,
        tumorProb: data.tumor_prob,
        gradcamImage: data.gradcam_image,
        inferenceTime: data.inference_time,
        imagePreview: data.original_image || preview,
        fileName: file.name,
      }
      addPrediction(result)
      if (onResult) onResult(result)
    } catch (err) {
      // Never invent a result for a medical scan: show the real error instead.
      setError(
        err instanceof TypeError
          ? 'Cannot reach the NeuroScan server. Is the backend running?'
          : err.message
      )
    } finally {
      setLoading(false)
    }
  }

  const clearImage = () => {
    setPreview(null)
    setFile(null)
    setError(null)
  }

  return (
    <div className="upload-card-wrapper">
      <AnimatePresence mode="wait">
        {!preview ? (
          <motion.div
            key="dropzone"
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -10 }}
            className={`dropzone ${isDragActive ? 'dragging' : ''}`}
            {...getRootProps()}
            id="image-dropzone"
          >
            <input {...getInputProps()} id="image-file-input" />
            <div className="dropzone-content">
              <div className="dropzone-icon-wrap">
                <motion.div
                  animate={{ y: isDragActive ? -8 : 0 }}
                  transition={{ type: 'spring', stiffness: 300, damping: 20 }}
                  className="dropzone-icon"
                >
                  {isDragActive ? <Image size={36} /> : <Upload size={36} />}
                </motion.div>
              </div>
              <h3 className="dropzone-title">
                {isDragActive ? 'Drop your scan here' : 'Upload Medical Scan'}
              </h3>
              <p className="dropzone-subtitle">
                Drag & drop Brain MRI or Breast Ultrasound image
              </p>
              <div className="dropzone-formats">
                <span className="badge badge-primary">PNG</span>
                <span className="badge badge-primary">JPG</span>
                <span className="badge badge-primary">JPEG</span>
                <span className="badge badge-cyan">NII</span>
                <span className="badge badge-cyan">NII.GZ</span>
              </div>
              <p className="dropzone-hint">or click to browse files</p>
            </div>

            {/* Animated border */}
            <div className="dropzone-border" />
          </motion.div>
        ) : (
          <motion.div
            key="preview"
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0, scale: 0.95 }}
            className="image-preview-card"
          >
            <div className="preview-header">
              <span className="badge badge-cyan">
                <Image size={12} />
                {file?.name}
              </span>
              <button className="clear-btn" onClick={clearImage} id="clear-image-btn">
                <X size={16} />
              </button>
            </div>

            <div className="preview-image-wrap">
              {preview === 'nifti-placeholder' ? (
                <div className="nifti-preview-placeholder">
                  <Brain size={64} style={{ color: 'var(--primary)' }} />
                  <span>NIfTI Volume Loaded</span>
                  <small>{file.name}</small>
                </div>
              ) : (
                <img
                  src={preview}
                  alt="Uploaded scan"
                  className="preview-image"
                  id="uploaded-image-preview"
                />
              )}
              <div className="preview-overlay">
                <div className="preview-overlay-content">
                  <Image size={24} color="white" />
                  <span>Medical Scan</span>
                </div>
              </div>
            </div>

            <div className="preview-info">
              <span className="preview-filename">{file?.name}</span>
              <span className="preview-size">{(file?.size / 1024).toFixed(0)} KB</span>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Error */}
      {error && (
        <motion.div
          className="error-message"
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
        >
          <AlertCircle size={16} />
          <span>{error}</span>
        </motion.div>
      )}

      {/* Analyze button */}
      <motion.button
        className={`btn btn-primary btn-lg analyze-btn ${!file || loading ? 'disabled' : ''}`}
        disabled={!file || loading}
        onClick={handleAnalyze}
        id="analyze-btn"
        whileHover={file && !loading ? { scale: 1.02 } : {}}
        whileTap={file && !loading ? { scale: 0.98 } : {}}
      >
        {loading ? (
          <>
            <Loader2 size={20} className="spin" />
            <span>Analyzing...</span>
          </>
        ) : (
          <>
            <Zap size={20} />
            <span>Analyze Image</span>
          </>
        )}
      </motion.button>

      {loading && (
        <motion.div
          className="loading-progress"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
        >
          <div className="loading-bar" />
          <p className="loading-text">Running EfficientNet-B0 inference...</p>
        </motion.div>
      )}
    </div>
  )
}
