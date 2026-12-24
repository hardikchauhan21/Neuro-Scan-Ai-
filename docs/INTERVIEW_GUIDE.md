# Interview guide

## 30 seconds

> NeuroScan screens brain MRI and breast ultrasound images for tumors. My first model scored 98%, so I tested whether that was real. I painted the tumor out of the scans, and it still said "tumor" for 94% of the brain images. I retrained it on pairs of scans with and without the tumor. Then I tried it on hospitals it had never seen, and it found only 20 to 34% of the brain tumors. So I trained it further with scans from more hospitals and kept three of them for the test. There it now finds 59% on contrast scans and 88% on FLAIR scans, with the same rate of false alarms. And with the tumor covered, it says "tumor" for 11% of brain scans instead of 94%.

## Two minutes

1. **First model.** EfficientNet-B0 with transfer learning, on scans from two public datasets. 98.0% accuracy on 1,157 test scans.
2. **Doubts.** 66% of test scans looked almost the same as a training scan. The Grad-CAM peak was inside the tumor for only 23% of brain scans.
3. **Proof.** Both datasets include outlines drawn by doctors, so I could cover each tumor and ask again. The answer hardly changed.
4. **First fix, which failed.** I covered tumors in one way during training. That test then looked solved, at 6%. When I covered them in a different way, it was still 82%. The model had learned to spot my editing. (`reports/counterfactual_first_try.json`)
5. **Second fix.** I covered tumors in four ways for training and kept a fifth for testing. I also covered healthy patches with the label unchanged, so the edit itself meant nothing. I removed every near-copy of a test scan and fixed the number of epochs in advance.
6. **Result.** On the fifth way: 94% down to 22% for brain and 70% down to 18% for breast. The heatmap peak is inside the tumor for 55% of brain scans, up from 23%.
7. **Second opinion.** A second network draws the tumor outline (Dice 0.82 brain, 0.77 breast). I first tried to let it change the answer itself. On healthy breast scans that went badly wrong, so I dropped it. As a check for disagreement it works.
8. **Outside test.** I collected 110 brain tumor patients from 5 hospitals, 100 healthy adults and 1,064 breast patients from 4 scanners. The model that looked fixed found 20 to 34% of the brain tumors at the held-out hospitals.
9. **Third training.** I added patients from two hospitals and two scanners, and random changes of contrast, noise and sharpness, so that the look of one scanner matters less. Three hospitals and two scanners never entered training. Results are above.
10. **Product.** A guard for pictures that are not scans, a "needs review" band, monitoring, tests and Docker.

## Questions to expect

**What is shortcut learning?**
A model finds an easier clue that happens to match the label in the data. If tumor and normal scans come from different sources, brightness or cropping can give the answer away. Test accuracy stays high because the test set has the same clue.

**Do you know which clue the first model used?**
No. The experiment shows that the tumor was mostly not needed. It does not show what replaced it. Swelling around a tumor also stays after covering it, so some of the remaining 11% may be fair.

**Why accept a lower accuracy?**
The 99.4% was measured on images that share the dataset's hidden clue. A new hospital would not have that clue. The model now depends far more on the thing it is supposed to detect, and it still finds 95.6% of the tumors in that test.

**Why did it fail at other hospitals?**
It had seen brain MRI from one collection only. The others differ in contrast, sharpness, how the skull is removed, and the type of scan. Its own test set could not show that, because the test scans came from the same collection as the training scans.

**How did you test it fairly?**
By hospital, not by scan. Three hospitals and two scanners are never used in training. Patients at the other places are also split, so I can compare "new patient" with "new hospital". My intervals resample whole patients, because 20 slices of one patient are not 20 independent results.

**Is the breast result as good as it looks?**
Not quite, and I found this myself. Every scan in BUS-BRA has a lesion, so a model could learn "this scanner means lesion". I added copies with the lesion covered to prevent that. It helped only in part: with the lesion covered, it still says "tumor" for 55% of scans from the scanners it trained on, and 32% from new ones. On new scanners it finds 88 to 91% of the real lesions, so it does use the lesion, but I would not quote that number without this one. I also can't measure false alarms there, because there are no healthy scans.

**What is Dice?**
Twice the shared area, divided by the sum of both areas. 1 is a perfect match. I average over every test tumor and count a missed one as 0. If I left out scans the network calls normal, the brain score would look better.

**Why two networks and not one with two outputs?**
I trained one with two outputs in an earlier version. Its outlines were good, but by itself it found only 88.5% of brain tumors. Two networks that make different mistakes are more useful: when they disagree, one of them is wrong, and that is when a person should look.

**What did the wider training cost?**
Confidence. It now sends 14% of brain scans and 41% of breast scans to a person, against 10% and 34% before. It clears 22 of 27 healthy breast scans instead of 26. The guard lets through 13 of 500 photos instead of 3. I accept that for a model that works outside its own dataset.

**Why report a baseline?**
86% of the test scans have a tumor, so always answering "tumor" already scores 86%.

**How does Grad-CAM work, and why did you write your own?**
It weights the last feature maps by how much each one raises the class score. In this network those gradients are constants, because only average pooling and one linear layer follow. So the heatmap is a weighted sum, with no backward pass. It is faster, and safe when several requests run at once. A test compares it with the pytorch-grad-cam library.

**How does the guard work?**
I take the 1,280 features before the last layer, scale them to length one, and fit PCA on the training scans. A picture that PCA reconstructs badly is unlike any training scan. The limit keeps 99% of validation scans. My first version skipped the scaling, and random noise got through, because noise gives weak features that look close to everything. A unit test caught it.

**Why 90% for "needs review"?**
It is a round number, not a tuned one. With the second opinion the app is right on 99% of the scans it answers. A clinic would choose the limit from the cost of a missed tumor.

**What is a Wilson interval?**
A confidence interval for a proportion that still behaves near 0% and 100%. The model cleared 22 of 27 healthy breast scans, and the interval is 63% to 92%, which shows how little 27 scans can tell you.

**How would you handle many users?**
The endpoint is a normal function, so FastAPI runs it in a worker thread and the server keeps answering. The service holds no state, so I can run more copies behind a load balancer. For heavy load I would add a queue and batch scans on a GPU.

**What would you do next?**
Healthy breast scans from the same scanners as the lesions, to remove the scanner clue and to measure false alarms. More tumor types from more hospitals, because the new brain scans are all lower-grade glioma. Then a lower decision threshold for contrast MRI, chosen on validation patients.

## Be ready to admit

- It is not safe for clinical use. At a new hospital it misses 4 in 10 tumors on contrast scans.
- The breast gain is partly a scanner clue, as explained above.
- The test set of healthy breast scans is small (27).
- I compared three rules for "the networks disagree" on the test set. They came out close, but the numbers may be slightly flattering.
- I have not tested the guard on other medical images, such as a chest X-ray.
- Scoring many slices of a 3D volume and keeping the worst raises false alarms. I have not measured it.

## Resume bullets

- Built a tumor screening app for brain MRI and breast ultrasound (PyTorch, FastAPI, React) that reaches 96.3% and 92.4% accuracy on 1,157 held-out scans.
- Found that a 98%-accurate first model relied on dataset shortcuts: it still answered "tumor" on 94% of brain scans after the tumor was removed. Retrained on counterfactual pairs and cut this to 11% on an edit never seen in training.
- Tested it on hospitals it had never seen, where it found only 20 to 34% of brain tumors. Retrained on several hospitals and raised this to 59% (contrast MRI) and 88% (FLAIR) at three held-out hospitals.
- Added an outline network as a second opinion (Dice 0.82 brain, 0.77 breast), a guard that refuses 487 of 500 non-scan photos, Prometheus metrics, Docker and 44 tests.
