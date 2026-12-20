# LiteIoT IDS: Project Proposal

|  |  |
| --- | --- |
| Course | Information Security |
| Instructor | Sir Nasir Ayub |
| Group members | Sehar Tariq (231196), Radeel Ayesha (231176) |
| Dataset | CICIoT2023 |

## Summary

We will build a small attack detector for smart home devices. It watches network traffic and says whether each connection is normal or an attack. A big model learns first, then teaches a tiny model. Only the tiny model runs on the router.

## Problem

Smart devices like cameras, plugs and sensors are easy to hack. Attackers use them for floods (DDoS), scans and botnets. Current detectors have two problems:

- **Too big.** Accurate models need several megabytes and are slow. A home router cannot run them.
- **Miss rare attacks.** Some attacks appear millions of times, others only a few thousand times. Models learn the common ones and miss the rare ones.

**Our question:** Can a tiny model run on a router and still catch attacks, including rare ones?

## Objectives

1. Build a tiny detector (a few thousand parameters) that can run on a router.
2. Keep it almost as accurate as big models, using a teacher and student setup.
3. Catch rare attacks better, by giving them more weight during training.
4. Test at three levels: attack or normal (2 classes), attack family (8 classes) and exact attack (34 classes).
5. Compare with common models and show which traffic features matter most.

## Dataset

We use CICIoT2023 from the Canadian Institute for Cybersecurity [1]. It was recorded in a real lab with 105 IoT devices.

| Fact | Value |
| --- | --- |
| Labels | 33 attacks + normal = 34 |
| Families | Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, Brute force |
| Features | 46 numbers per connection (rates, sizes, flags, timing) |
| Size | About 46 million rows |
| Our sample | Up to 10,000 rows per attack type |

The sample keeps rare attacks and cuts down very common ones. It also fits on a normal laptop.

## Proposed method

![The basic idea: the tiny model runs on the router and labels every connection](images/basic_idea.png)

Our method has three simple parts:

1. **Pick useful features.** Keep about 20 of the 46 features. Fewer features make the model smaller and faster.
2. **Teacher and student.** A big LightGBM model (the teacher) learns first. A tiny neural network (the student) then learns from the true labels and from the teacher’s soft answers, such as “90% DDoS, 10% DoS” [2].
3. **Extra weight on rare attacks.** Mistakes on rare attacks cost more during training, so the student does not ignore them [3].

![Teacher and student training: only the student goes on the router](images/teacher_student.png)

After training, the teacher is not needed. Only the tiny student goes on the router.

## Evaluation

We compare our student with 9 models: Logistic Regression, Naive Bayes, KNN, Decision Tree, Random Forest, XGBoost, LightGBM, MLP and 1D-CNN.

| Measure | What it tells us |
| --- | --- |
| Accuracy | How many connections were labelled right |
| Macro F1 | Score where rare attacks count as much as common ones |
| Model size (KB) | Memory needed on the router |
| Speed (ms) | Time to check one connection |

To show the results are not luck, we use 10-fold cross-validation and statistical tests. We also remove one part of the method at a time to show each part helps.

## Tools and timeline

**Tools:** Python, pandas, NumPy, scikit-learn, LightGBM, XGBoost, PyTorch, SciPy, Matplotlib, GitHub.

| Week | Work |
| --- | --- |
| 1 | Proposal, get and clean the data, pick features |
| 2 | Train teacher, student and other models |
| 3 | Run tests, make tables and figures |
| 4 | Write and review the final paper |

The weeks are our guess and may shift.

## Expected outcome

- A tiny trained detector of a few kilobytes (guess), against several megabytes for tree models.
- Better detection of rare attacks than a normal small model.
- Code on GitHub that anyone can run again.
- A final paper with results tables and figures.

## References

1. E. C. P. Neto et al., “CICIoT2023: A real-time dataset and benchmark for large-scale attacks in IoT environment,” Sensors, vol. 23, no. 13, 2023.
2. G. Hinton, O. Vinyals and J. Dean, “Distilling the knowledge in a neural network,” arXiv:1503.02531, 2015.
3. Y. Cui et al., “Class-balanced loss based on effective number of samples,” CVPR, 2019.
4. G. Ke et al., “LightGBM: A highly efficient gradient boosting decision tree,” NeurIPS, 2017.
