import { RadialBarChart, RadialBar, Cell, ResponsiveContainer, Tooltip } from 'recharts'
import './ProbabilityChart.css'

const CustomTooltip = ({ active, payload }) => {
  if (active && payload?.length) {
    return (
      <div className="custom-tooltip">
        <strong>{payload[0].name}</strong>: {payload[0].value.toFixed(2)}%
      </div>
    )
  }
  return null
}

export default function ProbabilityChart({ normalProb, tumorProb }) {
  const data = [
    { name: 'Normal', value: normalProb * 100, fill: '#10B981' },
    { name: 'Tumor',  value: tumorProb  * 100, fill: '#EF4444' },
  ]

  return (
    <div className="prob-chart-card card">
      <h4 className="prob-chart-title">Probability Distribution</h4>
      <div className="prob-chart-wrap">
        <ResponsiveContainer width="100%" height={200}>
          <RadialBarChart
            cx="50%"
            cy="50%"
            innerRadius="30%"
            outerRadius="80%"
            data={data}
            startAngle={180}
            endAngle={-180}
          >
            <RadialBar dataKey="value" cornerRadius={6} background={{ fill: 'rgba(255,255,255,0.04)' }}>
              {data.map((entry, index) => (
                <Cell key={index} fill={entry.fill} />
              ))}
            </RadialBar>
            <Tooltip content={<CustomTooltip />} />
          </RadialBarChart>
        </ResponsiveContainer>
      </div>
      <div className="prob-chart-legend">
        {data.map((d) => (
          <div key={d.name} className="legend-item">
            <div className="legend-dot" style={{ background: d.fill }} />
            <span className="legend-name">{d.name}</span>
            <span className="legend-val">{d.value.toFixed(2)}%</span>
          </div>
        ))}
      </div>
    </div>
  )
}
