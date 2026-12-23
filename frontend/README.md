# NeuroScan web app

React and Vite. The API serves the built app, so production needs no separate web server.

```bash
npm ci
npm run dev      # http://localhost:5173, talks to the API on port 5001
npm run lint
npm run build    # writes dist/, which the API serves
```

- `src/api.js` holds every call to the server.
- `src/context/ModelInfoContext.jsx` loads the measured results from `/model-info`. Pages must read
  scores from there and never contain typed-in numbers.
