# 🧠 NeuroScan AI — Medical Tumor Detection Frontend

React.js frontend for the AI-powered Medical Tumor Detection system using EfficientNet-B0.

## Tech Stack

| Layer      | Technology                              |
|------------|-----------------------------------------|
| Frontend   | React 18 + Vite                         |
| Routing    | React Router v7                          |
| Animations | Framer Motion                           |
| Charts     | Recharts                                |
| Icons      | Lucide React                            |
| PDF        | jsPDF                                   |
| HTTP       | Fetch API (axios included)              |

## Project Structure

```
frontend/
├── public/
│   └── brain.svg             # App favicon
│
└── src/
    ├── context/
    │   ├── ThemeContext.jsx   # Dark/light mode
    │   └── PredictionContext.jsx  # Prediction history store
    │
    ├── components/
    │   ├── Sidebar.jsx / .css     # Collapsible sidebar
    │   ├── Navbar.jsx / .css      # Top navbar
    │   ├── UploadCard.jsx / .css  # Drag-and-drop upload
    │   ├── PredictionCard.jsx / .css  # Diagnosis result
    │   ├── ProbabilityChart.jsx / .css # Radial chart
    │   ├── GradCAMCard.jsx / .css      # Heatmap viewer
    │   └── Footer.jsx / .css          # Footer
    │
    ├── pages/
    │   ├── Dashboard.jsx / .css  # Home dashboard
    │   ├── Upload.jsx / .css     # Upload & analyze
    │   ├── Analytics.jsx / .css  # Training metrics
    │   ├── GradCAM.jsx / .css    # GradCAM explainer
    │   └── About.jsx / .css      # Project info
    │
    ├── App.jsx   # Router + layout
    ├── main.jsx  # React entry
    └── index.css # Design system / global styles
```

## Running the Frontend

```bash
cd frontend
npm install
npm run dev
```

Opens at: http://localhost:5173

## Connecting to the Backend

The frontend sends a POST request to `http://localhost:5000/predict` with a `FormData` containing the image.

Expected response JSON from Flask/FastAPI:
```json
{
  "prediction": "Normal",
  "confidence": 0.9888,
  "normal_prob": 0.9888,
  "tumor_prob": 0.0112,
  "gradcam_image": "<base64_encoded_png>",
  "inference_time": "0.09"
}
```

If the backend is not running, the app falls back to **Demo Mode** (simulated prediction).

## Features

- ✅ Drag-and-drop image upload
- ✅ Real-time AI prediction with confidence ring
- ✅ GradCAM heatmap visualization (with zoom modal)
- ✅ Download GradCAM image
- ✅ Download PDF report (jsPDF)
- ✅ Training analytics charts (loss, accuracy, confusion matrix)
- ✅ Prediction history
- ✅ Dark/Light mode toggle
- ✅ Responsive design
- ✅ Smooth page transitions (Framer Motion)
- ✅ Demo mode when backend is offline

---
© 2025 NeuroScan AI
