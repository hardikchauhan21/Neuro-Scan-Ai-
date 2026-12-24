// The built app is served by the API itself; the Vite dev server runs on another port.
export const API_BASE = import.meta.env.DEV ? 'http://localhost:5001' : ''

export const percent = (value, digits = 1) =>
  value == null ? '–' : `${(value * 100).toFixed(digits)}%`

export async function getModelInfo() {
  const response = await fetch(`${API_BASE}/model-info`)
  if (!response.ok) throw new Error(`The server answered ${response.status}.`)
  return response.json()
}

export async function analyseScan(file) {
  const form = new FormData()
  form.append('image', file)
  const response = await fetch(`${API_BASE}/predict`, { method: 'POST', body: form })
  const body = await response.json().catch(() => null)
  if (!response.ok) throw new Error(body?.detail || `Analysis failed (error ${response.status}).`)
  return {
    prediction: body.prediction,
    confidence: body.confidence,
    normalProb: body.normal_prob,
    tumorProb: body.tumor_prob,
    organ: body.organ,
    needsReview: body.needs_review,
    networksDisagree: body.networks_disagree,
    requestId: body.request_id,
    gradcamImage: body.gradcam_image,
    outlineImage: body.outline_image ? `data:image/jpeg;base64,${body.outline_image}` : null,
    outlineShare: body.outline_share,
    inferenceTime: body.inference_time,
    imagePreview: body.original_image,
    fileName: file.name,
  }
}
