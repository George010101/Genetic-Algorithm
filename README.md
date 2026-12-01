# Genetic Algorithm with Random Forest for Feature Selection on Cybersecurity Data

Feature selection on cybersecurity datasets using a **Genetic Algorithm (GA)** with a **Random Forest (RF)** fitness evaluator.

**Author:** Georg Thamer Francis
**Presented to:** Prof. Selim Akyokus
---

## Overview

Feature selection removes redundant features and keeps the ones that matter for the response variable. There are three main types of methods: filter, wrapper and embedded.

This project uses a GA, which is a metaheuristic, evolutionary, wrapper-based method. It iteratively modifies feature subsets by combining parents according to their fitness. Fitness is the **F1-score** of a Random Forest trained on the subset. F1 is used because both datasets are imbalanced.

## Datasets

The full datasets are not included in this repository. Download them from the original sources.

| Dataset | Task | Features | Instances | Normal / Malicious |
|---|---|---|---|---|
| [Processed CERT Insider Threat (CTI framework)](https://ieee-dataport.org/documents/processedcertinsiderthreatdatasetusing-cti-framework) | Classifies internal employee behavior as malicious or normal | 41 (+1 label) | 1,000 (sample data) | 949 / 51 |
| [WUSTL-IIoT-2021](https://ieee-dataport.org/documents/wustl-iiot-2021) | Classifies Industrial IoT traffic as normal or attack | 48 (+1 label) | 1,048,575 | 972,137 / 76,438 |

## How the Algorithm Works

1. **Initial population:** Each chromosome is a binary vector, one gene per feature (1 = selected, 0 = not selected). Parameters:
   - `population_size`: number of chromosomes.
   - `num_features`: number of predictor columns in `x_train`.
   - `min_features`: the minimum number of features per chromosome.
   - `max_features`: the maximum number of features per chromosome.
2. **Fitness evaluation:** A scikit-learn Random Forest is trained on each chromosome's feature subset. The F1-score is the fitness. This runs on every chromosome in every generation.
3. **Parent selection:**
   - **Elitism:** `elite_percent` (a value between 0 and 1) is the share of top chromosomes preserved for the next generation.
   - **Roulette wheel:** Fitness is normalized (`weight_norm`) and cumulatively summed (`weight_comu`). A random number between 0 and 1 is drawn. The first chromosome whose cumulative weight exceeds it is selected, so fitter chromosomes are picked more often.
4. **Crossover (one-point):** Two parents produce a child. The child takes genes from parent 1 before a random crossover point and from parent 2 after it.
5. **Mutation:** Child genes are flipped (0 <-> 1) according to the mutation rate (**20%**). This adds diversity, prevents premature convergence and explores new feature combinations.
6. **Termination check:** The stopping criterion is the maximum number of iterations.
7. **Replacement (elitism):** The best chromosomes of the current generation are copied directly into the next one.
8. **Iteration:** The loop repeats (evaluation -> selection -> crossover -> mutation -> replacement) until termination. The final elite chromosomes give the selected feature subset.

## Hyperparameters

| Parameter | Meaning | Insider Threat (this script) | WUSTL-IIoT-2021 |
|---|---|---|---|
| `population_size` | Chromosomes per generation | 20 | 2 |
| `min_features` | Minimum selected features per chromosome | 2 | 2 |
| `max_features` | Maximum selected features per chromosome | all features (no cap) | 4 |
| `elite_percent` | Fraction of top chromosomes carried over unchanged | 0.4 | 0.4 |
| `mutation_probability` | Mutation rate | 0.2 | 0.2 |
| `max_iterations` | Number of generations | 8 | 2 |

WUSTL-IIoT-2021 uses only 2 generations because of hardware limits. The run trains `population_size x max_iterations` random forests, and the dataset has over 1M rows.

## Complexity

- **Time:** O(G x P x T x N x F' x log(N) x D)
- **Space:** O(N x F + T x N x D)

| Symbol | Meaning |
|---|---|
| P | Population size |
| G | Generations |
| F | Total features |
| F' | Selected features per chromosome |
| N | Training samples |
| M | Test samples |
| T | Number of RF trees |
| D | Tree depth |

## Usage

1. Download the dataset(s) from the links above.
2. Update the CSV path in the script.
3. Install dependencies: `pandas`, `numpy`, `scikit-learn`, `matplotlib`.
4. Run `<script_name>.py`.

The script splits the data 70/30, runs the GA, then plots the final selected features, a selection timeline across generations, and the last generation in which each feature was selected. It also prints a summary.

### Using WUSTL-IIoT-2021

The included script is written for the Insider Threat CSV. To run it on WUSTL-IIoT-2021, change:

- the target column to `Target` (instead of `potential_threat`),
- the dropped columns to `StartTime`, `LastTime`, `SrcAddr` and `DstAddr` (instead of `user` and `first_use_date`),
- the hyperparameters to the WUSTL column above (set `max_features = 4`).

## References

1. [Processed CERT Insider Threat dataset (CTI framework), IEEE DataPort](https://ieee-dataport.org/documents/processedcertinsiderthreatdatasetusing-cti-framework)
2. [WUSTL-IIoT-2021, IEEE DataPort](https://ieee-dataport.org/documents/wustl-iiot-2021)
3. [Genetic Algorithm in Python, DataCamp](https://www.datacamp.com/tutorial/genetic-algorithm-python)
4. [Feature Selection Using Genetic Algorithm: Complete Beginner-Friendly Guide, Medium](https://medium.com/@ela.markovic/feature-selection-using-genetic-algorithm-complete-beginner-friendly-guide-198496393728#0f37)
