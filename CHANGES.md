# What changed in version 2

| Area | Before | Now |
|---|---|---|
| The model | 98% accurate, but mostly ignored the tumor | Trained on pairs with the tumor covered, so it depends far more on the tumor |
| Uploads that are not scans | Ordinary photos got a confident "Normal" | A guard refuses anything unlike the training scans |
| Uncertain answers | Always "Tumor" or "Normal" | Scores below 90% are shown as "needs review" |
| Analytics page | Example numbers typed into the page | Reads the saved results in `reports/` |
| Testing the model | One accuracy figure | Results per organ with 95% intervals, near-duplicate check, tumor-covering test, heatmap check |
| Where the tumor is | Heatmap only | A second network draws an outline, and disagreement between the two sends the scan to review |
| Heatmap | Hooks and a second pass, not safe for parallel requests | Computed directly from one forward pass |
| API | Blocked other requests while predicting | Runs in worker threads, with readiness check, metrics and request ids |
| Page | No menu on phones | Works on phones and loads faster |
| Delivery | Manual setup | One Docker image, automatic checks on every push |

The first version is still on the `main` branch, and its model is `models/original_model.pth`.
