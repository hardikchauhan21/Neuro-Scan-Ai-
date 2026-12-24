import { percent } from '../api'
import { useModelInfo } from '../context/ModelInfoContext'
import './Analytics.css'

const range = (ci) => (ci ? `${percent(ci[0])} to ${percent(ci[1])}` : '')

function ResultRows({ results }) {
  return (
    <>
      {Object.entries(results).map(([name, m]) => (
        <tr key={name}>
          <td className="class-name">{{ all: 'Both', brain: 'Brain MRI', breast: 'Breast ultrasound' }[name]}</td>
          <td>{m.n}</td>
          <td title={`95% interval ${range(m.accuracy_95ci)}`}>{percent(m.accuracy)}</td>
          <td>{percent(m.baseline_accuracy)}</td>
          <td>{percent(m.recall)}</td>
          <td>{percent(m.specificity)}</td>
        </tr>
      ))}
    </>
  )
}

export default function Analytics() {
  const { status, evaluation } = useModelInfo()

  if (!evaluation?.test) {
    return (
      <div className="page-container analytics-page">
        <h1 className="page-title">Model results</h1>
        <p className="page-subtitle">
          {status === 'loading' ? 'Loading…' : 'No evaluation report is available from the server.'}
        </p>
      </div>
    )
  }

  const { test, gradcam, comparison, outlines, second_opinion: opinion } = evaluation
  const { tn, fp, fn, tp } = test.all.confusion_matrix
  const { original, multisite: served } = comparison ?? {}
  const outside = evaluation.external?.after['new site']
  const outsideBefore = evaluation.external?.before['new site']
  // "shift" is the way of covering a tumor that training never used, so it is the fair test.
  const covered = (model, organ) => model.erasure.shift[organ].still_tumor_after_erasing_tumor
  const missed = (rule) => opinion.brain[rule].tumors_called_normal + opinion.breast[rule].tumors_called_normal
  const kpis = [
    ['Test accuracy', percent(test.all.accuracy), `${test.all.n} scans`],
    ['Brain MRI', percent(test.brain.accuracy), `${test.brain.n} scans`],
    ['Breast ultrasound', percent(test.breast.accuracy), `${test.breast.n} scans`],
    ['Healthy breast scans cleared', percent(test.breast.specificity), `${test.breast.confusion_matrix.tn} of ${test.breast.confusion_matrix.tn + test.breast.confusion_matrix.fp}`],
  ]
  const findings = [
    served && ['The first model scored higher but looked in the wrong place',
      `With the tumor covered up, it still said "Tumor" for ${percent(covered(original, 'brain'), 0)} of brain scans. This model does so for ${percent(covered(served, 'brain'), 0)}. That is better, not perfect.`],
    outside && ['It is weaker at other hospitals',
      `At hospitals it never learned from, it finds ${percent(outside['brain, contrast']['tumors found'].share, 0)} of brain tumors on contrast scans and ${percent(outside['brain, FLAIR']['tumors found'].share, 0)} on FLAIR scans. Before it learned from several hospitals, it found ${percent(outsideBefore['brain, contrast']['tumors found'].share, 0)} and ${percent(outsideBefore['brain, FLAIR']['tumors found'].share, 0)}.`],
    ['Tumors are missed',
      `${fn} of ${fn + tp} tumor scans were called normal. Never use this app to rule a tumor out.`],
    outlines && ['The outline is a guess',
      `It overlaps the doctor-drawn one with a Dice score of ${outlines.brain.mean_dice.toFixed(2)} for brain and ${outlines.breast.mean_dice.toFixed(2)} for breast scans, where 1 is a perfect match. It also marks something in ${percent(outlines.breast.drawn_on_healthy_scans, 0)} of healthy breast scans.`],
    opinion && ['Two networks have to agree',
      `If they don't, the scan is marked for review. That cuts tumors wrongly cleared from ${missed('before')} to ${missed('with_second_opinion')}.`],
    gradcam && ['A heatmap is not an outline',
      `Its hottest point is inside the doctor-drawn outline for ${percent(gradcam.brain.hottest_pixel_in_tumor, 0)} of brain scans and ${percent(gradcam.breast.hottest_pixel_in_tumor, 0)} of breast scans.`],
    ['Accuracy alone flatters the model',
      `Most of these scans show a tumor, so always answering "Tumor" would already score ${percent(test.all.baseline_accuracy)}.`],
  ].filter(Boolean)
  const versus = served && [
    ['Accuracy, brain', (m) => m.test.brain.accuracy],
    ['Accuracy, breast', (m) => m.test.breast.accuracy],
    ['Tumors found, brain', (m) => m.test.brain.recall],
    ['Tumors found, breast', (m) => m.test.breast.recall],
    ['Healthy breast scans cleared', (m) => m.test.breast.specificity],
    ['Still says "Tumor" with the tumor covered, brain', (m) => covered(m, 'brain')],
    ['Still says "Tumor" with the tumor covered, breast', (m) => covered(m, 'breast')],
    ['Heatmap peak inside the tumor, brain', (m) => m.heatmap.brain.hottest_pixel_in_tumor],
    ['Heatmap peak inside the tumor, breast', (m) => m.heatmap.breast.hottest_pixel_in_tumor],
  ]

  return (
    <div className="page-container analytics-page">
      <div>
        <h1 className="page-title">Model results</h1>
        <p className="page-subtitle">
          Measured on held-out scans. Every number comes from the evaluation report on the server.
        </p>
      </div>

      <div className="kpi-row kpi-row-4">
        {kpis.map(([label, value, note]) => (
          <div key={label} className="kpi-card">
            <div className="kpi-value">{value}</div>
            <div className="kpi-label">{label}</div>
            <div className="kpi-label">{note}</div>
          </div>
        ))}
      </div>

      <div className="card">
        <h3 className="chart-title">What to know before trusting these numbers</h3>
        <ul className="findings">
          {findings.map(([title, text]) => (
            <li key={title}><strong>{title}.</strong> {text}</li>
          ))}
        </ul>
      </div>

      <div className="bottom-grid">
        <div className="card">
          <h3 className="chart-title">Results by scan type</h3>
          <div className="cls-table-wrap">
            <table className="cls-table">
              <thead>
                <tr>
                  <th>Scans</th><th>Count</th><th>Accuracy</th><th>Always &quot;Tumor&quot;</th>
                  <th>Tumors found</th><th>Normals cleared</th>
                </tr>
              </thead>
              <tbody>
                <ResultRows results={test} />
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <h3 className="chart-title">Confusion matrix, all test scans</h3>
          <div className="confusion-grid">
            {[
              ['Normal, called normal', tn, true], ['Normal, called tumor', fp, false],
              ['Tumor, called normal', fn, false], ['Tumor, called tumor', tp, true],
            ].map(([label, value, right]) => (
              <div key={label} className={`confusion-cell ${right ? 'right' : 'wrong'}`}>
                <div className="confusion-value">{value}</div>
                <div className="confusion-label">{label}</div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {versus && (
        <div className="card">
          <h3 className="chart-title">Why this model replaced the first one</h3>
          <div className="cls-table-wrap">
            <table className="cls-table">
              <thead><tr><th>Measured on the same scans</th><th>First model</th><th>This model</th></tr></thead>
              <tbody>
                {versus.map(([label, value]) => (
                  <tr key={label}>
                    <td className="class-name">{label}</td><td>{percent(value(original))}</td><td>{percent(value(served))}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="page-subtitle">The tumors were covered in a way that was never used in training.</p>
        </div>
      )}
    </div>
  )
}
