import './Footer.css'

export default function Footer() {
  return (
    <footer className="footer" id="main-footer">
      <div className="footer-inner">
        <div className="footer-brand">
          <span className="footer-logo">🧠</span>
          <div>
            <div className="footer-title">NeuroScan AI</div>
            <div className="footer-sub">Research demo, not a medical device</div>
          </div>
        </div>

        <div className="footer-info">
          <span>PyTorch</span>
          <span className="footer-dot">·</span>
          <span>EfficientNet-B0</span>
          <span className="footer-dot">·</span>
          <span>GradCAM</span>
          <span className="footer-dot">·</span>
          <span>React</span>
        </div>

        <div className="footer-copy">
          A doctor must confirm every result
        </div>
      </div>
    </footer>
  )
}
