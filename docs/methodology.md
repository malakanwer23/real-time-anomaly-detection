# Machine learning methodology

The numbers here come from [evaluation_results.md](evaluation_results.md) and from `python -m ml.feature_study`. Both can be reproduced from the repository.

## Simulated system

One simulation step stands for 10 seconds. `simulator/plant.py` contains the constants.

| Channel | How it behaves | Why it is included |
|---|---|---|
| Status | Random switching with long dwell times | Defines what is normal for the other channels |
| Current | 0.5, 8 or 13 A by status, times the load | Main sign of what the motor is really doing |
| Voltage | 230 V minus 0.4 V per ampere | Shows supply problems |
| Temperature | Moves 8% of the way to its target each step | Reacts late, so it separates slow from sudden effects |
| Pressure | 1.0, 4.0 or 5.5 bar by status, times the load | Shows whether the pump moves liquid |
| Vibration | 0.3, 1.8 or 2.8 mm/s by status, times the load | Early sign of mechanical wear |

The load is a mean-reverting random walk around 1. Because current, pressure and vibration share it, they rise and fall together. All constants are illustrative values chosen for this project, not measurements of a real pump.

## Preprocessing decisions

**Physical limits are wide.** A pressure of 9 bar is unusual but possible, so it must reach the model. A pressure of 9,999 bar is a corrupt record and gets blanked.

**The median and interquartile range describe normal operation.** The training data contains faults, and these two statistics react less to extreme values than the mean and standard deviation do.

**Gaps are filled from the past only.** The last value is carried forward for up to three steps. Longer gaps get the median for the current status. Interpolation would need the next reading, which a live system does not have.

**The timeline is split, not shuffled.** Faults last up to 40 steps. A random split would put parts of the same fault into both sets.

## Features

| Feature | Meaning | Fault it targets |
|---|---|---|
| `<reading>_dev` (five) | Distance from the median for this status, in units of normal spread | Contextual |
| `max_abs_dev` | The largest of those distances | Point |
| `max_abs_sustained_dev` | The same, after a rolling median over 12 steps | Drift |
| `min_log_change` | Logarithm of the typical step-to-step change in the quietest channel | Frozen sensor |

### How the features were chosen

The first version used a rolling mean and standard deviation. Its evaluation showed that most Isolation Forest false alarms came within 12 steps after a real fault: one spike stayed in the rolling window and kept raising alarms. That run used the evaluation data, so the evaluation period was seen once before the features were changed.

The replacement was chosen on three separately generated datasets with seeds 7, 8 and 9. The evaluation data uses seed 42. Mean values for Isolation Forest over the three:

| Feature set | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Raw readings and status | 0.283 | 0.224 | 0.250 | 0.750 |
| Deviations only | 0.552 | 0.406 | 0.468 | 0.802 |
| Summaries only | 0.719 | 0.514 | 0.596 | 0.894 |
| Deviations and summaries (used) | 0.654 | 0.442 | 0.527 | 0.913 |

The three summary features alone reach a higher F1 at this threshold. The combined set was kept because it ranks observations best (ROC-AUC) and retains the direction and channel of each deviation. This is a judgment call; the opposite choice would also be defensible.

## Isolation Forest

The algorithm builds many random trees. Each tree takes a random sample of rows and keeps splitting it: pick a random feature, then a random value between that feature's minimum and maximum. An unusual row tends to end up alone after few splits, while a row in a dense region needs many.

The score is based on the average path length over all trees:

$$s(x) = 2^{-E[h(x)] / c(n)}$$

Here `h(x)` is the number of splits needed to isolate `x`, and `c(n)` is the average path length expected for a sample of size `n`. Values near 1 mean the row is isolated quickly.

**Why it fits here.** It needs no labels, tolerates some faults in the training data, does not depend on feature scaling and scores quickly in bulk.

**Assumptions.** Anomalies are few and lie away from the bulk of the data. When a fault is common or sits inside a dense region, the algorithm misses it.

**Limitations.** It scores each row on its own and knows nothing about time, which is why sequences must be turned into features. Splits use one feature at a time, so it can miss a broken relationship between two features that each look normal. A spike in a single channel can also be missed: many splits fall on the other, normal features. That is visible in the point fault recall of 0.606.

| Parameter | Value | Effect |
|---|---|---|
| `n_estimators` | 200 | More trees give steadier scores and take longer |
| `max_samples` | 256 | Rows per tree; small samples keep anomalies from hiding each other |
| `contamination` | 0.03 | Sets the alarm threshold, see below |
| `random_state` | 42 | Makes training reproducible |

### Contamination

Contamination does not change the trees. After training, scikit-learn sets the threshold so that this share of the training rows counts as anomalous. A higher value lowers the threshold, which finds more faults and raises more false alarms:

| Contamination | Precision | Recall |
|---|---|---|
| 0.01 | 0.977 | 0.252 |
| 0.03 | 0.676 | 0.490 |
| 0.05 | 0.510 | 0.648 |
| 0.10 | 0.319 | 0.801 |

The value 0.03 was fixed before evaluation as an assumed fault rate. Picking the best row from this table would tune the model on its own test.

### Score convention

The API reports the anomaly score `s(x)` minus the threshold. Positive scores are anomalies and higher means more unusual. scikit-learn uses the opposite sign, and `AnomalyDetector.score_features` converts it in one place.

## Local Outlier Factor

LOF compares the density around a row with the density around its 35 nearest neighbours. A row in a much thinner region than its neighbours is an outlier.

It was chosen over One-Class SVM for two reasons. The operating states form clusters of different density, which is the situation LOF was designed for. One-Class SVM would also need its kernel width tuned, and without labelled validation data there is no sound way to do that.

LOF compares distances, so its features are standardized first. Isolation Forest does not need that step.

| | Isolation Forest | LOF |
|---|---|---|
| Idea | Easy to separate | Thinner than its surroundings |
| Point faults | Recall 0.606 | Recall 0.879 |
| Contextual faults | Recall 1.000 | Recall 0.472 |
| Bulk scoring | Faster | Slower: searches the training rows for each new row |
| Single row | Slower: visits 200 trees | Faster |
| Faults in the training data | Tolerated well | Similar faults can form their own dense cluster and look normal |

LOF raised 345 false alarms and Isolation Forest 80, which decided the default model. LOF remains available through `ACTIVE_MODEL=lof`.

## Evaluation

| Metric | Question it answers here |
|---|---|
| Precision | How many alarms were real? |
| Recall | How many abnormal rows raised an alarm? |
| F1 | Single value that is high only when both are high |
| ROC-AUC | How often does an abnormal row score higher than a normal one, whatever the threshold? |

Accuracy is left out on purpose. A model that never raises an alarm would reach 95.7% on this data.

A **false negative** is a missed fault, which can mean damaged equipment. A **false positive** costs an operator's time, and frequent ones teach people to ignore alarms. Which matters more depends on the equipment, and contamination is the setting that trades one for the other.

ROC-AUC is reported because both classes are present. It says nothing about the chosen threshold and looks favourable when anomalies are rare, so read it together with precision.

### Labels at row level

Every row inside a fault counts as anomalous, including the first steps of a drift that no method could see yet. This lowers recall for collective faults. Labels also end exactly when a fault ends, so an alarm one step later counts as false.

## Speed

Two cases are timed: one observation with its history, as in live operation, and the whole evaluation set at once. Both cover feature building and scoring but not HTTP or SQLite. Single observations are far slower per row because Pandas and scikit-learn have a fixed cost per call.

The figures depend on the processor, on other running programs and on library versions. They compare the two algorithms on one machine and do not predict performance elsewhere.

## New observations after training

1. The API validates the observation.
2. The service reads the sensor's previous 15 rows from SQLite: 12 for the rolling window and 3 for gap filling.
3. The stored preprocessor builds features with the medians from training. Nothing is refitted.
4. The model returns a score, and the observation and prediction are saved together.

The first few observations of a new sensor have little history. Their rolling features then use the rows available, and the change feature starts from a neutral value.
