import { Bell, Search, User } from 'lucide-react'
import { useLocation } from 'react-router-dom'
import './Navbar.css'

const titles = {
  '/':          { title: 'Dashboard', subtitle: 'AI Medical Tumor Detection System' },
  '/upload':    { title: 'Upload Scan', subtitle: 'Analyze Brain MRI & Breast Ultrasound' },
  '/analytics': { title: 'Analytics', subtitle: 'Model performance & training metrics' },
  '/gradcam':   { title: 'GradCAM Visualization', subtitle: 'Explainable AI heatmaps' },
  '/about':     { title: 'About', subtitle: 'Project information & documentation' },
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
        <div className="search-box" id="global-search">
          <Search size={15} />
          <input type="text" placeholder="Search..." />
        </div>

        <div className="nav-badge badge-primary badge">
          EfficientNet-B0
        </div>

        <div className="tooltip-wrapper">
          <button className="btn btn-ghost btn-icon" id="notifications-btn">
            <Bell size={18} />
          </button>
          <span className="tooltip">Notifications</span>
        </div>

        <div className="nav-user-avatar" id="user-profile" style={{ background: 'var(--bg-card)', border: '1px solid var(--border)' }}>
          <User size={16} style={{ color: 'var(--text-primary)' }} />
        </div>
      </div>
    </header>
  )
}
