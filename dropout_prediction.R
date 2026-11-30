############################################################
# Predicting Student Graduation and dropout Using Logistic Regression: An Empirical Study with the Student Graduation Dataset
# Anh Minh Nhat Doan
# Saviour Limbu
# ITC775-001-FA25: Enterprise Data Analytics
# Instructor: Raju Mainali
############################################################

## 0. Package setup

# Install packages once (uncomment if needed)
# install.packages("pROC")
# install.packages("ggplot2")

library(pROC)
library(ggplot2)
getwd()
# Optional: set your working directory
# setwd("C:/path/to/your/folder")

############################################################
## 1. Load the dataset
############################################################

graduation <- read.csv("graduation_dataset.csv", stringsAsFactors = FALSE)

# Initial data inspection
str(graduation)
head(graduation)
table(graduation$Target)

# Keep only Graduate and Dropout (in case other labels exist)
graduation <- graduation[graduation$Target %in% c("Dropout", "Graduate"), ]
table(graduation$Target)

# Convert Target to binary factor: reference = "Graduate", event = "Dropout"
graduation$Target <- factor(
  graduation$Target,
  levels = c("Graduate", "Dropout")
)
table(graduation$Target)

# Convert all predictor variables (all except Target) to numeric
graduation[, -which(names(graduation) == "Target")] <-
  lapply(
    graduation[, -which(names(graduation) == "Target")],
    function(x) type.convert(x, as.is = TRUE)
  )

str(graduation)

############################################################
## 2. Handle missing values
############################################################

# Check missingness
colSums(is.na(graduation))

# Drop rows with any missing values (simple approach)
graduation <- na.omit(graduation)
nrow(graduation)
table(graduation$Target)

############################################################
## 3. Train/Test split
############################################################

set.seed(123)
n <- nrow(graduation)
train_index <- sample(1:n, size = 0.7 * n)

train_data <- graduation[train_index, ]
test_data  <- graduation[-train_index, ]

nrow(train_data)
nrow(test_data)

############################################################
## 4. Logistic regression model
############################################################

# Fit logistic regression using all predictors
logit_model <- glm(
  Target ~ .,
  data   = train_data,
  family = binomial
)

summary(logit_model)

############################################################
## 5. Predictions on test set
############################################################

# Predicted probabilities of Dropout
test_prob <- predict(
  logit_model,
  newdata = test_data,
  type    = "response"
)

head(test_prob)

# Class labels using 0.5 threshold
test_pred <- ifelse(test_prob >= 0.5, "Dropout", "Graduate")
test_pred <- factor(test_pred, levels = levels(test_data$Target))

############################################################
## 6. Confusion matrix & classification metrics 
############################################################

cm <- table(
  Predicted = test_pred,
  Actual    = test_data$Target
)
cm

# Accuracy
accuracy <- sum(diag(cm)) / sum(cm)

# Sensitivity (Recall) for Dropout
sensitivity <- cm["Dropout", "Dropout"] / sum(cm[, "Dropout"])

# Specificity for Graduate
specificity <- cm["Graduate", "Graduate"] / sum(cm[, "Graduate"])

# Precision for Dropout
precision <- cm["Dropout", "Dropout"] / sum(cm["Dropout", ])

metrics <- c(
  Accuracy   = accuracy,
  Sensitivity = sensitivity,
  Specificity = specificity,
  Precision   = precision
)
metrics

############################################################
## 7. ROC curve & AUC (Test and Train) 
############################################################

# Test AUC
roc_obj_test <- roc(test_data$Target, test_prob)
auc_test <- auc(roc_obj_test)
auc_test

# Train AUC
train_prob <- predict(
  logit_model,
  newdata = train_data,
  type    = "response"
)
roc_obj_train <- roc(train_data$Target, train_prob)
auc_train <- auc(roc_obj_train)
auc_train

# Plot ROC curve for test set
plot(
  roc_obj_test,
  col  = "blue",
  lwd  = 3,
  main = "ROC Curve – Test Set (Dropout Prediction)"
)
abline(a = 0, b = 1, lty = 2)

############################################################
## 8. Odds ratios & confidence intervals (Dropout factors)
############################################################

coef_table <- summary(logit_model)$coefficients

# Odds ratios
odds_ratios <- exp(coef_table[, 1])

# 95% CI for coefficients, then transform to OR scale
conf_int    <- confint(logit_model)      # may take a moment
conf_int_or <- exp(conf_int)

results_table <- data.frame(
  Variable    = rownames(coef_table),
  Coefficient = round(coef_table[, 1], 4),
  Odds_Ratio  = round(odds_ratios, 4),
  CI_lower    = round(conf_int_or[, 1], 4),
  CI_upper    = round(conf_int_or[, 2], 4),
  p_value     = round(coef_table[, 4], 4),
  row.names   = NULL
)

# View top 15 variables by absolute coefficient size
results_table_top15 <- results_table[
  order(abs(results_table$Coefficient), decreasing = TRUE),
][1:15, ]

results_table_top15

############################################################
## 9. Early Warning Dropout Risk System
############################################################

# Attach risk scores to test_data
test_data$risk_score <- test_prob

# Define risk levels based on probability thresholds
# (You can adjust 0.25 and 0.40 later if needed)
test_data$risk_level <- cut(
  test_data$risk_score,
  breaks = c(0, 0.25, 0.40, 1),
  labels = c("Low Risk", "Moderate Risk", "High Risk"),
  include.lowest = TRUE
)

table(test_data$risk_level)

############################################################
## 10. Plots for report/slide deck 
############################################################

### 10.1 Risk score distribution histogram ----

ggplot(test_data, aes(x = risk_score)) +
  geom_histogram(bins = 30, color = "white") +
  labs(
    title = "Distribution of Predicted Dropout Risk Scores",
    x     = "Predicted Dropout Probability",
    y     = "Number of Students"
  )

### 10.2 Number of students in each risk level

ggplot(test_data, aes(x = risk_level)) +
  geom_bar() +
  labs(
    title = "Students by Dropout Risk Level",
    x     = "Risk Level",
    y     = "Count"
  )

### 10.3 Coefficient / Odds Ratio plot 

# Remove intercept for plotting
coef_plot_df <- subset(results_table, Variable != "(Intercept)")

# Optional: keep only top N by |Coefficient| for readability
top_n <- 20
coef_plot_df <- coef_plot_df[
  order(abs(coef_plot_df$Coefficient), decreasing = TRUE),
][1:min(top_n, nrow(coef_plot_df)), ]

ggplot(coef_plot_df,
       aes(x = reorder(Variable, Odds_Ratio),
           y = Odds_Ratio)) +
  geom_point() +
  coord_flip() +
  labs(
    title = "Odds Ratios of Predictors (Top Variables)",
    x     = "Predictor",
    y     = "Odds Ratio"
  ) +
  geom_hline(yintercept = 1, linetype = "dashed")

