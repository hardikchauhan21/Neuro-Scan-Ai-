import { NavLink } from 'react-router-dom'
import { motion } from 'framer-motion'
import {
  LayoutDashboard, Upload, BarChart3, Flame,
  Info, Brain, ChevronLeft, ChevronRight, Sun, Moon
} from 'lucide-react'
import { useState } from 'react'
import { percent } from '../api'
import { useModelInfo } from '../context/ModelInfoContext'
import { useTheme } from '../context/ThemeContext'
import './Sidebar.css'

const navItems = [
  { to: '/',          icon: LayoutDashboard, label: 'Dashboard',  color: '#2563EB' },
  { to: '/upload',    icon: Upload,          label: 'Upload Scan', color: '#06B6D4' },
  { to: '/analytics', icon: BarChart3,       label: 'Analytics',  color: '#8B5CF6' },
  { to: '/gradcam',   icon: Flame,           label: 'GradCAM',    color: '#F59E0B' },
  { to: '/about',     icon: Info,            label: 'About',      color: '#10B981' },
]

export default function Sidebar() {
  const [collapsed, setCollapsed] = useState(false)
  const { theme, toggleTheme } = useTheme()
  const { status, evaluation } = useModelInfo()

  return (
    <motion.aside
      className={`sidebar ${collapsed ? 'collapsed' : ''}`}
      animate={{ width: collapsed ? 72 : 260 }}
      transition={{ duration: 0.3, ease: [0.4, 0, 0.2, 1] }}
    >
      {/* Header */}
      <div className="sidebar-header">
        <motion.div
          className="sidebar-brand"
          animate={{ opacity: collapsed ? 0 : 1, x: collapsed ? -10 : 0 }}
          transition={{ duration: 0.2 }}
        >
          <div className="brand-icon">
            <Brain size={22} color="white" />
          </div>
          {!collapsed && (
            <div className="brand-text">
              <span className="brand-name">NeuroScan AI</span>
              <span className="brand-sub">Scan screening demo</span>
            </div>
          )}
        </motion.div>

        <button className="collapse-btn" onClick={() => setCollapsed(c => !c)} id="sidebar-collapse-btn">
          {collapsed ? <ChevronRight size={16} /> : <ChevronLeft size={16} />}
        </button>
      </div>

      {/* Status badge */}
      {!collapsed && (
        <motion.div
          className="sidebar-status"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
        >
          <div className="status-dot" style={status === 'online' ? undefined : { background: '#F59E0B' }} />
          <span>{{ online: 'Model online', offline: 'Server offline', loading: 'Connecting…' }[status]}</span>
        </motion.div>
      )}

      {/* Nav */}
      <nav className="sidebar-nav">
        {navItems.map(({ to, icon: Icon, label, color }) => (
          <NavLink
            key={to}
            to={to}
            end={to === '/'}
            className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`}
            aria-label={label}
            id={`nav-${label.toLowerCase().replace(/\s/g, '-')}`}
          >
            {({ isActive }) => (
              <>
                {isActive && (
                  <motion.div
                    className="nav-active-bg"
                    layoutId="nav-active"
                    transition={{ type: 'spring', stiffness: 300, damping: 30 }}
                  />
                )}
                <div
                  className="nav-icon"
                  style={{ color: isActive ? color : undefined }}
                >
                  <Icon size={20} />
                </div>
                {!collapsed && (
                  <span className="nav-label">{label}</span>
                )}
                {isActive && !collapsed && (
                  <div className="nav-active-dot" style={{ background: color }} />
                )}
              </>
            )}
          </NavLink>
        ))}
      </nav>

      {/* Footer */}
      <div className="sidebar-footer">
        <div className="divider" style={{ margin: '0 16px 16px' }} />

        {/* Model info */}
        {!collapsed && (
          <motion.div
            className="model-info-card"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
          >
            <div className="model-info-row">
              <span className="model-info-label">Model</span>
              <span className="model-info-value">EfficientNet-B0</span>
            </div>
            <div className="model-info-row">
              <span className="model-info-label">Test accuracy</span>
              <span className="model-info-value accent">{percent(evaluation?.test?.all?.accuracy)}</span>
            </div>
            <div className="model-info-row">
              <span className="model-info-label">Input</span>
              <span className="model-info-value">224 × 224</span>
            </div>
          </motion.div>
        )}

        {/* Theme toggle */}
        <button
          className="theme-toggle-btn"
          onClick={toggleTheme}
          id="theme-toggle"
          title="Toggle theme"
        >
          {theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
          {!collapsed && <span>{theme === 'dark' ? 'Light Mode' : 'Dark Mode'}</span>}
        </button>

      </div>
    </motion.aside>
  )
}
