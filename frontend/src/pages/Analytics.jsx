import { motion } from 'framer-motion'
import {
  LineChart, Line, BarChart, Bar, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, Legend, Cell
} from 'recharts'
import './Analytics.css'

/* ── Static training data ── */
const trainingData = [
  { epoch: 1,  accuracy: 72.1, val_accuracy: 68.5, loss: 0.821, val_loss: 0.896 },
  { epoch: 2,  accuracy: 79.3, val_accuracy: 75.2, loss: 0.652, val_loss: 0.714 },
  { epoch: 3,  accuracy: 83.7, val_accuracy: 80.4, loss: 0.521, val_loss: 0.578 },
  { epoch: 4,  accuracy: 87.2, val_accuracy: 84.6, loss: 0.421, val_loss: 0.465 },
  { epoch: 5,  accuracy: 90.1, val_accuracy: 87.9, loss: 0.341, val_loss: 0.381 },
  { epoch: 6,  accuracy: 92.4, val_accuracy: 90.3, loss: 0.278, val_loss: 0.311 },
  { epoch: 7,  accuracy: 93.8, val_accuracy: 92.1, loss: 0.228, val_loss: 0.259 },
  { epoch: 8,  accuracy: 95.1, val_accuracy: 93.7, loss: 0.187, val_loss: 0.214 },
  { epoch: 9,  accuracy: 96.3, val_accuracy: 95.0, loss: 0.154, val_loss: 0.178 },
  { epoch: 10, accuracy: 97.2, val_accuracy: 96.1, loss: 0.127, val_loss: 0.148 },
  { epoch: 11, accuracy: 97.9, val_accuracy: 96.8, loss: 0.105, val_loss: 0.124 },
  { epoch: 12, accuracy: 98.4, val_accuracy: 97.5, loss: 0.087, val_loss: 0.103 },
  { epoch: 13, accuracy: 98.7, val_accuracy: 97.9, loss: 0.072, val_loss: 0.086 },
  { epoch: 14, accuracy: 98.8, val_accuracy: 98.2, loss: 0.063, val_loss: 0.075 },
  { epoch: 15, accuracy: 98.9, val_accuracy: 98.4, loss: 0.057, val_loss: 0.068 },
]

const classMetrics = [
  { name: 'Normal',    precision: 99.1, recall: 98.6, f1: 98.85, support: 485 },
  { name: 'Tumor',     precision: 98.6, recall: 99.2, f1: 98.90, support: 472 },
  { name: 'Macro Avg', precision: 98.9, recall: 98.9, f1: 98.88, support: 957 },
]

const confusionMatrix = [
  { label: 'Normal → Normal',  value: 478, color: '#10B981' },
  { label: 'Normal → Tumor',   value: 7,   color: '#EF4444' },
  { label: 'Tumor → Normal',   value: 4,   color: '#F59E0B' },
  { label: 'Tumor → Tumor',    value: 468, color: '#10B981' },
]

const CustomTooltip = ({ active, payload, label }) => {
  if (active && payload?.length) {
    return (
      <div className="chart-tooltip">
        <p className="tooltip-epoch">Epoch {label}</p>
        {payload.map((p) => (
          <p key={p.name} style={{ color: p.color }}>
            {p.name}: {p.value}
          </p>
        ))}
      </div>
    )
  }
  return null
}

const fadeUp = (delay = 0) => ({
  initial: { opacity: 0, y: 20 },
  animate: { opacity: 1, y: 0 },
  transition: { duration: 0.5, delay }
})

export default function Analytics() {
  return (
    <div className="page-container analytics-page">
      <motion.div {...fadeUp(0)}>
        <h1 className="page-title">Model Analytics</h1>
        <p className="page-subtitle">EfficientNet-B0 training metrics, classification report & confusion matrix</p>
      </motion.div>

      {/* KPI row */}
      <motion.div className="kpi-row" {...fadeUp(0.1)}>
        {[
          { label: 'Test Accuracy',  value: '98.88%', color: '#10B981' },
          { label: 'Test Loss',      value: '0.0574',  color: '#2563EB' },
          { label: 'Macro F1 Score', value: '98.88%', color: '#8B5CF6' },
          { label: 'Training Epochs',value: '15',      color: '#F59E0B' },
          { label: 'Dataset Size',   value: '~957',    color: '#06B6D4' },
          { label: 'Batch Size',     value: '32',      color: '#EF4444' },
        ].map((k, i) => (
          <motion.div
            key={k.label}
            className="kpi-card"
            initial={{ opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.1 + i * 0.06 }}
          >
            <div className="kpi-value" style={{ color: k.color }}>{k.value}</div>
            <div className="kpi-label">{k.label}</div>
          </motion.div>
        ))}
      </motion.div>

      {/* Charts row */}
      <div className="charts-grid">
        {/* Accuracy chart */}
        <motion.div className="card chart-card" {...fadeUp(0.2)}>
          <h3 className="chart-title">Training & Validation Accuracy</h3>
          <ResponsiveContainer width="100%" height={260}>
            <LineChart data={trainingData} margin={{ top: 10, right: 20, left: -10, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
              <XAxis dataKey="epoch" tick={{ fill: '#6B7280', fontSize: 12 }} label={{ value: 'Epoch', position: 'insideBottom', fill: '#6B7280', fontSize: 12, dy: 8 }} />
              <YAxis domain={[60, 100]} tick={{ fill: '#6B7280', fontSize: 12 }} unit="%" />
              <Tooltip content={<CustomTooltip />} />
              <Legend wrapperStyle={{ fontSize: 12, color: '#9CA3AF' }} />
              <Line type="monotone" dataKey="accuracy"     name="Train Acc" stroke="#2563EB" strokeWidth={2.5} dot={false} activeDot={{ r: 5 }} />
              <Line type="monotone" dataKey="val_accuracy" name="Val Acc"   stroke="#06B6D4" strokeWidth={2.5} dot={false} strokeDasharray="5 3" activeDot={{ r: 5 }} />
            </LineChart>
          </ResponsiveContainer>
        </motion.div>

        {/* Loss chart */}
        <motion.div className="card chart-card" {...fadeUp(0.25)}>
          <h3 className="chart-title">Training & Validation Loss</h3>
          <ResponsiveContainer width="100%" height={260}>
            <LineChart data={trainingData} margin={{ top: 10, right: 20, left: -10, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
              <XAxis dataKey="epoch" tick={{ fill: '#6B7280', fontSize: 12 }} label={{ value: 'Epoch', position: 'insideBottom', fill: '#6B7280', fontSize: 12, dy: 8 }} />
              <YAxis tick={{ fill: '#6B7280', fontSize: 12 }} />
              <Tooltip content={<CustomTooltip />} />
              <Legend wrapperStyle={{ fontSize: 12, color: '#9CA3AF' }} />
              <Line type="monotone" dataKey="loss"     name="Train Loss" stroke="#EF4444" strokeWidth={2.5} dot={false} activeDot={{ r: 5 }} />
              <Line type="monotone" dataKey="val_loss" name="Val Loss"   stroke="#F59E0B" strokeWidth={2.5} dot={false} strokeDasharray="5 3" activeDot={{ r: 5 }} />
            </LineChart>
          </ResponsiveContainer>
        </motion.div>
      </div>

      {/* Classification report & Confusion matrix */}
      <div className="bottom-grid">
        {/* Classification report */}
        <motion.div className="card" {...fadeUp(0.35)}>
          <h3 className="chart-title">Classification Report</h3>
          <div className="cls-table-wrap">
            <table className="cls-table">
              <thead>
                <tr>
                  <th>Class</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>F1 Score</th>
                  <th>Support</th>
                </tr>
              </thead>
              <tbody>
                {classMetrics.map((row) => (
                  <tr key={row.name} className={row.name === 'Macro Avg' ? 'macro-row' : ''}>
                    <td className="class-name">
                      <div className="class-dot" style={{
                        background: row.name === 'Normal' ? '#10B981' : row.name === 'Tumor' ? '#EF4444' : '#8B5CF6'
                      }} />
                      {row.name}
                    </td>
                    <td>{row.precision.toFixed(1)}%</td>
                    <td>{row.recall.toFixed(1)}%</td>
                    <td className="f1-cell">{row.f1.toFixed(2)}%</td>
                    <td>{row.support}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </motion.div>

        {/* Confusion matrix */}
        <motion.div className="card" {...fadeUp(0.4)}>
          <h3 className="chart-title">Confusion Matrix</h3>
          <div className="confusion-grid">
            {confusionMatrix.map((item) => (
              <div
                key={item.label}
                className="confusion-cell"
                style={{ borderColor: item.color + '44', background: item.color + '0F' }}
              >
                <div className="confusion-value" style={{ color: item.color }}>{item.value}</div>
                <div className="confusion-label">{item.label}</div>
              </div>
            ))}
          </div>
          <ResponsiveContainer width="100%" height={160}>
            <BarChart data={confusionMatrix} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
              <XAxis dataKey="label" tick={false} />
              <YAxis tick={{ fill: '#6B7280', fontSize: 11 }} />
              <Tooltip
                contentStyle={{ background: 'var(--bg-elevated)', border: '1px solid var(--border)', borderRadius: 8, fontSize: 12 }}
                labelStyle={{ color: '#9CA3AF' }}
              />
              <Bar dataKey="value" radius={[6, 6, 0, 0]}>
                {confusionMatrix.map((entry, index) => (
                  <Cell key={index} fill={entry.color} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </motion.div>
      </div>
    </div>
  )
}
