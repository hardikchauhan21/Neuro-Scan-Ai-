# Interview guide

## 30 seconds

> NeuroScan screens brain MRI and breast ultrasound images for tumors. My first model scored 98%, so I tested whether that number was real. I painted the tumor out of the scans, and the model still said "tumor" for 94% of the brain images. It had learned something about the dataset, not about tumors. I retrained it on pairs of scans with and without the tumor. On a way of hiding tumors that it had never seen, that number fell to 22%. Accuracy on brain scans went from 99.4% to 96.4%, and I think that is the right trade. Then I added a second network that outlines the tumor. When the two disagree, a person looks, and that halved the tumors it wrongly clears, from 12 to 6 of 990.

## Two minutes

1. **First model.** EfficientNet-B0 with transfer learning, on scans from two public datasets. 98.0% accuracy on 1,157 test scans.
2. **Doubts.** 66% of test scans looked almost the same as a training scan. The Grad-CAM peak was inside the tumor for only 23% of brain scans.
3. **Proof.** Both datasets include outlines drawn by doctors, so I could cover each tumor and ask again. The answer hardly changed.
4. **First fix, which failed.** I covered tumors in one way during training. That test then looked solved, at 6%. When I covered them in a different way, it was still 82%. The model had learned to spot my editing. (`reports/counterfactual_first_try.json`)
5. **Second fix.** I covered tumors in four ways for training and kept a fifth for testing. I also covered healthy patches with the label unchanged, so the edit itself meant nothing. I removed every near-copy of a test scan and fixed the number of epochs in advance.
6. **Result.** On the fifth way: 94% down to 22% for brain and 70% down to 18% for breast. The heatmap peak is inside the tumor for 55% of brain scans, up from 23%.
7. **Second opinion.** A second network draws the tumor outline (Dice 0.79 brain, 0.76 breast). I first tried to let it change the answer itself. On healthy breast scans that went badly wrong, 26% cleared instead of 96%, so I dropped it. As a check for disagreement it works.
8. **Product.** A guard for pictures that are not scans, a "needs review" band, monitoring, tests and Docker.

## Questions to expect

**What is shortcut learning?**
A model finds an easier clue that happens to match the label in the data. If tumor and normal scans come from different sources, brightness or cropping can give the answer away. Test accuracy stays high because the test set has the same clue.

**Do you know which clue the first model used?**
No. The experiment shows that the tumor was mostly not needed. It does not show what replaced it. Swelling around a tumor also stays after covering it, so some of the remaining 22% may be fair.

**Why accept a lower accuracy?**
The 99.4% was measured on images that share the dataset's hidden clue. A new hospital would not have that clue. I can't prove the new model does better there without outside data, and I say so. But it now depends on the thing it is supposed to detect.

**What did it cost?**
Missed tumors. The first model found 98.6% of them and this one finds 94.8%, which is 51 misses out of 990. For a screening tool that matters, so I would lower the decision threshold next, using validation data.

**What is Dice?**
Twice the shared area, divided by the sum of both areas. 1 is a perfect match. I average over every test tumor and count a missed one as 0. If I left out scans the network calls normal, the brain score would look better, 0.83.

**Why two networks and not one with two outputs?**
I trained one with two outputs. Its outlines were good, but by itself it found only 88.5% of brain tumors. Two networks that make different mistakes are more useful: when they disagree, one of them is wrong, and that is when a person should look.

**What did the second opinion cost?**
Fewer clear answers on breast scans: 66% instead of 72%. It marks something in 20 of 27 healthy breast scans. There were few healthy breast scans to learn from.

**Why report a baseline?**
86% of the test scans have a tumor, so always answering "tumor" already scores 86%.

**How does Grad-CAM work, and why did you write your own?**
It weights the last feature maps by how much each one raises the class score. In this network those gradients are constants, because only average pooling and one linear layer follow. So the heatmap is a weighted sum, with no backward pass. It is faster, and safe when several requests run at once. A test compares it with the pytorch-grad-cam library.

**How does the guard work?**
I take the 1,280 features before the last layer, scale them to length one, and fit PCA on the training scans. A picture that PCA reconstructs badly is unlike any training scan. The limit keeps 99% of validation scans. My first version skipped the scaling, and random noise got through, because noise gives weak features that look close to everything. A unit test caught it.

**Why 90% for "needs review"?**
It is a round number, not a tuned one. Together with the second opinion it raises accuracy to 99.3% for brain and 100% for breast (103 scans), while sending 10% of brain scans and 34% of breast scans to a person. A clinic would choose it from the cost of a missed tumor.

**What is a Wilson interval?**
A confidence interval for a proportion that still behaves near 0% and 100%. The model cleared 26 of 27 healthy breast scans, and the interval is 82% to 99%, which shows how little 27 scans can tell you.

**How would you handle many users?**
The endpoint is a normal function, so FastAPI runs it in a worker thread and the server keeps answering. The service holds no state, so I can run more copies behind a load balancer. For heavy load I would add a queue and batch scans on a GPU.

**What would you do next?**
Get data where tumor and normal scans come from the same scanners, with patient IDs, and test on a hospital the model has never seen. For breast, clean the data first: a [2023 letter](https://pmc.ncbi.nlm.nih.gov/articles/PMC10293973/) reports that about 19% of BUSI images are duplicates and some carry two labels.

## Be ready to admit

- It is not safe for clinical use, and more accuracy on this test set would not change that.
- The breast test set is small.
- I compared three rules for "the networks disagree" on the test set. They came out close, but the numbers may be slightly flattering.
- I have not tested the guard on other medical images, such as a chest X-ray.
- Scoring many slices of a 3D volume and keeping the worst raises false alarms. I have not measured it.

## Resume bullets

- Built a tumor screening app for brain MRI and breast ultrasound (PyTorch, FastAPI, React) that reaches 96.4% and 89.8% accuracy on 1,157 held-out scans.
- Found that a 98%-accurate first model relied on dataset shortcuts: it still answered "tumor" on 94% of brain scans after the tumor was removed. Retrained on counterfactual pairs and cut this to 22% on an edit never seen in training.
- Trained a second network to outline tumors (Dice 0.79 brain, 0.76 breast) and used disagreement between the two as a safety check, halving confidently missed tumors from 12 to 6 of 990.
- Added an out-of-distribution guard that refuses 497 of 500 non-scan photos and accepts 98.5% of real scans, with a low-confidence review band, Prometheus metrics, Docker and 39 tests.
