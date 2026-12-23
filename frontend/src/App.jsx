import { lazy, Suspense } from 'react'
import { BrowserRouter, Routes, Route, useLocation } from 'react-router-dom'
import { AnimatePresence, motion } from 'framer-motion'
import { ThemeProvider } from './context/ThemeContext'
import { ModelInfoProvider } from './context/ModelInfoContext'
import { PredictionProvider } from './context/PredictionContext'
import Sidebar from './components/Sidebar'
import Navbar from './components/Navbar'
import Footer from './components/Footer'
import Dashboard from './pages/Dashboard'
import Upload from './pages/Upload'
import GradCAM from './pages/GradCAM'
import About from './pages/About'
import './App.css'

// Loaded on demand: the charts library is large and only two views need it.
const Analytics = lazy(() => import('./pages/Analytics'))

function AnimatedRoutes() {
  const location = useLocation()

  return (
    <AnimatePresence mode="wait">
      <motion.div
        key={location.pathname}
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        exit={{ opacity: 0, y: -8 }}
        transition={{ duration: 0.3, ease: [0.4, 0, 0.2, 1] }}
        style={{ flex: 1 }}
      >
        <Routes location={location}>
          <Route path="/"          element={<Dashboard />} />
          <Route path="/upload"    element={<Upload />} />
          <Route path="/analytics" element={<Suspense fallback={null}><Analytics /></Suspense>} />
          <Route path="/gradcam"   element={<GradCAM />} />
          <Route path="/about"     element={<About />} />
        </Routes>
      </motion.div>
    </AnimatePresence>
  )
}

function AppLayout() {
  return (
    <div className="app-layout">
      {/* Gradient background mesh */}
      <div className="gradient-mesh" aria-hidden="true">
        <div className="gradient-orb gradient-orb-1" />
        <div className="gradient-orb gradient-orb-2" />
        <div className="gradient-orb gradient-orb-3" />
      </div>

      <Sidebar />

      <div className="main-content">
        <Navbar />
        <AnimatedRoutes />
        <Footer />
      </div>
    </div>
  )
}

export default function App() {
  return (
    <BrowserRouter>
      <ThemeProvider>
        <ModelInfoProvider>
          <PredictionProvider>
            <AppLayout />
          </PredictionProvider>
        </ModelInfoProvider>
      </ThemeProvider>
    </BrowserRouter>
  )
}
