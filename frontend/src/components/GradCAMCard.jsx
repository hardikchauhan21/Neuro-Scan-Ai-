import { motion } from 'framer-motion'
import { Download, Flame, ZoomIn, Brain } from 'lucide-react'
import { useState } from 'react'
import './GradCAMCard.css'

export default function GradCAMCard({ originalImage, gradcamImage }) {
  const [zoomed, setZoomed] = useState(null)
  const isNiftiPlaceholder = originalImage === 'nifti-placeholder'

  const downloadGradcam = () => {
    if (!gradcamImage) return
    const link = document.createElement('a')
    link.href = `data:image/png;base64,${gradcamImage}`
    link.download = `gradcam_${Date.now()}.png`
    link.click()
  }

  const gradcamSrc = gradcamImage
    ? `data:image/png;base64,${gradcamImage}`
    : null

  return (
    <div className="gradcam-wrapper">
      <div className="gradcam-grid">
        {/* Original */}
        <motion.div
          className="gradcam-panel"
          initial={{ opacity: 0, x: -20 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.5 }}
        >
          <div className="gradcam-panel-header">
            <span className="badge badge-cyan">Original MRI</span>
            <button
              className="zoom-btn"
              onClick={() => setZoomed('original')}
              id="zoom-original-btn"
            >
              <ZoomIn size={14} />
            </button>
          </div>
          <div className="gradcam-image-wrap">
            {isNiftiPlaceholder ? (
              <div className="nifti-preview-placeholder" style={{ height: '100%' }}>
                <Brain size={54} style={{ color: 'var(--primary)' }} />
                <span>NIfTI Volume</span>
                <small>Start backend to extract slice preview</small>
              </div>
            ) : (
              <img
                src={originalImage}
                alt="Original scan"
                className="gradcam-image"
                id="original-scan-image"
              />
            )}
          </div>
          <div className="gradcam-panel-footer">
            <span className="panel-note">Input to model</span>
          </div>
        </motion.div>

        {/* GradCAM */}
        <motion.div
          className="gradcam-panel"
          initial={{ opacity: 0, x: 20 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.5, delay: 0.1 }}
        >
          <div className="gradcam-panel-header">
            <span className="badge badge-warning">
              <Flame size={12} />
              GradCAM Heatmap
            </span>
            <button
              className="zoom-btn"
              onClick={() => setZoomed('gradcam')}
              id="zoom-gradcam-btn"
              disabled={!gradcamSrc}
            >
              <ZoomIn size={14} />
            </button>
          </div>
          <div className="gradcam-image-wrap heatmap-wrap">
            {gradcamSrc ? (
              <img
                src={gradcamSrc}
                alt="GradCAM heatmap"
                className="gradcam-image"
                id="gradcam-heatmap-image"
              />
            ) : (
              <div className="gradcam-placeholder">
                <div className="heatmap-demo">
                  {/* Demo gradient to show where heatmap would appear */}
                  <div className="heatmap-overlay" />
                  {isNiftiPlaceholder ? (
                    <div className="nifti-preview-placeholder" style={{ height: '100%', opacity: 0.4 }}>
                      <Brain size={54} style={{ color: 'var(--primary)' }} />
                    </div>
                  ) : (
                    <img
                      src={originalImage}
                      alt="Base"
                      className="gradcam-image"
                      style={{ opacity: 0.4 }}
                    />
                  )}
                </div>
                <div className="placeholder-badge">
                  <Flame size={16} />
                  <span>Connect backend for real GradCAM</span>
                </div>
              </div>
            )}
          </div>
          <div className="gradcam-panel-footer">
            <span className="panel-note">Attention regions (red = high activation)</span>
            {gradcamSrc && (
              <button className="btn btn-ghost btn-sm" onClick={downloadGradcam} id="download-gradcam-btn">
                <Download size={12} />
                Save
              </button>
            )}
          </div>
        </motion.div>
      </div>

      {/* Legend */}
      <div className="gradcam-legend">
        <span className="legend-title">Activation Intensity:</span>
        <div className="legend-gradient" />
        <span className="legend-low">Low</span>
        <span className="legend-high">High</span>
      </div>

      {/* Zoom modal */}
      {zoomed && (
        <motion.div
          className="zoom-modal-overlay"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          onClick={() => setZoomed(null)}
          id="zoom-modal-overlay"
        >
          <motion.img
            src={zoomed === 'original' ? originalImage : gradcamSrc}
            alt="Zoomed view"
            className="zoom-modal-image"
            initial={{ scale: 0.8 }}
            animate={{ scale: 1 }}
            onClick={(e) => e.stopPropagation()}
          />
        </motion.div>
      )}
    </div>
  )
}
