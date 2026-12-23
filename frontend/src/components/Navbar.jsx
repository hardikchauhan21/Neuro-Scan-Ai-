import { useLocation } from 'react-router-dom'
import './Navbar.css'

const titles = {
  '/':          { title: 'Dashboard', subtitle: 'Tumor screening demo for brain MRI and breast ultrasound' },
  '/upload':    { title: 'Upload Scan', subtitle: 'Analyze Brain MRI & Breast Ultrasound' },
  '/analytics': { title: 'Analytics', subtitle: 'How the model did on held-out scans' },
  '/gradcam':   { title: 'GradCAM Visualization', subtitle: 'Where the model looked' },
  '/about':     { title: 'About', subtitle: 'What this project is and is not' },
}

export default function Navbar() {
  const location = useLocation()
  const info = titles[location.pathname] || titles['/']

  return (
    <header className="navbar">
      <div className="navbar-left">
        <div>
          <h1 className="navbar-title">{info.title}</h1>
          <p className="navbar-subtitle">{info.subtitle}</p>
        </div>
      </div>

      <div className="navbar-right">
        <div className="nav-badge badge-primary badge">
          EfficientNet-B0
        </div>
      </div>
    </header>
  )
}
