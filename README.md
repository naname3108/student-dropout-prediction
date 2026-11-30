# Student Dropout Early Warning

A logistic regression model in R that predicts whether a student will graduate or drop out, and turns the predicted probabilities into a **low / moderate / high risk** early warning system advisors can act on.

| Accuracy | Dropout precision | Dropout sensitivity | Graduate specificity | AUC |
|----------|-------------------|---------------------|----------------------|-----|
| 0.916 | 0.934 | 0.843 | 0.963 | **0.960** |

ITC 775: Enterprise Data Analytics, Missouri State University, Fall 2025.
Team: **Anh Minh Nhat Doan** and **Saviour Limbu**.

| | |
|---|---|
| ![ROC curve](graphs/roc_curve.png) | ![Risk levels](graphs/risk_levels.png) |
| ![Odds ratios](graphs/odds_ratios.png) | ![Risk histogram](graphs/risk_hist.png) |

## What we did

1. **Data.** 3,630 students (graduates and dropouts) with 35 academic, financial and demographic features from the Kaggle Student Graduation dataset.
2. **Cleaning.** Removed missing values, converted variables to the right types, and split the data into training and test sets.
3. **Model.** Logistic regression (`glm`, binomial), evaluated with a confusion matrix, ROC curve and AUC (`pROC`).
4. **Interpretation.** Odds ratios show which factors raise or lower dropout risk. Academic performance and economic factors (such as tuition being up to date) matter most.
5. **Early warning.** Predicted probabilities are binned into low, moderate and high risk tiers so advisors know whom to contact first.

## How to run

1. Download `graduation_dataset.csv` (see [data/README.md](data/README.md)) and put it next to `dropout_prediction.R`.
2. Open the script in RStudio, install the packages once with `install.packages(c("pROC", "ggplot2"))`, and run it.

## Documents

- [Final report (PDF)](docs/Final_Report.pdf)
- [Presentation slides (PDF)](docs/Slides.pdf)

## Tech

R, RStudio, logistic regression (glm), pROC, ggplot2.
