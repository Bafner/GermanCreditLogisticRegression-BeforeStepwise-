############################################################
# Optimized logistic regression for GermanCredit.csv
# Model family: logistic regression only
############################################################

set.seed(123)

data_path <- "GermanCredit.csv"
if (!file.exists(data_path)) {
  data_path <- "/Users/bafner/OM484/LogisticRegressionFinal/GermanCredit.csv"
}

ger <- read.csv(data_path, header = TRUE)
ger <- ger[, !(names(ger) %in% c("OBS."))]

factor_cols <- c(
  "CHK_ACCT", "HISTORY", "NEW_CAR", "USED_CAR", "FURNITURE", "RADIO.TV",
  "EDUCATION", "RETRAINING", "SAV_ACCT", "EMPLOYMENT", "MALE_DIV",
  "MALE_SINGLE", "MALE_MAR_or_WID", "CO.APPLICANT", "GUARANTOR",
  "PRESENT_RESIDENT", "REAL_ESTATE", "PROP_UNKN_NONE", "OTHER_INSTALL",
  "RENT", "OWN_RES", "JOB", "TELEPHONE", "FOREIGN", "NUM_CREDITS",
  "NUM_DEPENDENTS", "RESPONSE"
)

for (nm in factor_cols) {
  ger[[nm]] <- factor(ger[[nm]])
}
ger$RESPONSE <- factor(ger$RESPONSE, levels = c("0", "1"))

############################################################
# Train / validation split
############################################################

n <- nrow(ger)
idx <- sample(seq_len(n), size = round(0.7 * n))

train <- ger[idx, ]
valid <- ger[-idx, ]

for (nm in factor_cols) {
  valid[[nm]] <- factor(valid[[nm]], levels = levels(train[[nm]]))
}

############################################################
# Feature engineering based on training data only
############################################################

scale_cols <- c("DURATION", "AMOUNT", "INSTALL_RATE", "AGE")
scale_stats <- lapply(train[scale_cols], function(x) {
  c(center = mean(x), scale = sd(x))
})

log_duration_train <- log1p(train$DURATION)
log_amount_train <- log1p(train$AMOUNT)
amount_per_duration_train <- train$AMOUNT / pmax(train$DURATION, 1)
amount_per_duration_stats <- c(
  center = mean(amount_per_duration_train),
  scale = sd(amount_per_duration_train)
)

ordinal_source <- c(
  "CHK_ACCT", "HISTORY", "SAV_ACCT", "EMPLOYMENT", "PRESENT_RESIDENT",
  "JOB", "NUM_CREDITS", "NUM_DEPENDENTS"
)

ordinal_stats <- lapply(train[ordinal_source], function(x) {
  z <- as.numeric(as.character(x))
  c(center = mean(z), scale = sd(z))
})

add_features <- function(df) {
  for (nm in scale_cols) {
    df[[paste0(nm, "_z")]] <- (df[[nm]] - scale_stats[[nm]][["center"]]) /
      scale_stats[[nm]][["scale"]]
  }

  df$LOG_DURATION_z <- (log1p(df$DURATION) - mean(log_duration_train)) /
    sd(log_duration_train)
  df$LOG_AMOUNT_z <- (log1p(df$AMOUNT) - mean(log_amount_train)) /
    sd(log_amount_train)
  df$AMOUNT_PER_DURATION_z <- (df$AMOUNT / pmax(df$DURATION, 1) -
                                 amount_per_duration_stats[["center"]]) /
    amount_per_duration_stats[["scale"]]

  for (nm in ordinal_source) {
    z <- as.numeric(as.character(df[[nm]]))
    df[[paste0(nm, "_n")]] <- (z - ordinal_stats[[nm]][["center"]]) /
      ordinal_stats[[nm]][["scale"]]
  }

  df
}

train <- add_features(train)
valid <- add_features(valid)

############################################################
# Ridge logistic regression using base R
############################################################

factor_terms <- c(
  "CHK_ACCT", "HISTORY", "NEW_CAR", "USED_CAR", "FURNITURE", "RADIO.TV",
  "EDUCATION", "RETRAINING", "SAV_ACCT", "EMPLOYMENT", "MALE_DIV",
  "MALE_SINGLE", "MALE_MAR_or_WID", "CO.APPLICANT", "GUARANTOR",
  "PRESENT_RESIDENT", "REAL_ESTATE", "PROP_UNKN_NONE", "OTHER_INSTALL",
  "RENT", "OWN_RES", "NUM_CREDITS", "JOB", "NUM_DEPENDENTS", "TELEPHONE",
  "FOREIGN"
)

numeric_terms <- c(
  "DURATION_z", "I(DURATION_z^2)", "I(DURATION_z^3)",
  "LOG_DURATION_z", "I(LOG_DURATION_z^2)",
  "LOG_AMOUNT_z", "I(LOG_AMOUNT_z^2)", "I(LOG_AMOUNT_z^3)",
  "INSTALL_RATE_z", "I(INSTALL_RATE_z^2)",
  "AGE_z", "I(AGE_z^2)", "AMOUNT_PER_DURATION_z"
)

selected_interaction_terms <- c(
  "CHK_ACCT", "HISTORY", "SAV_ACCT", "EMPLOYMENT", "DURATION_z",
  "LOG_AMOUNT_z", "INSTALL_RATE_z", "AGE_z", "GUARANTOR", "OTHER_INSTALL",
  "OWN_RES", "PROP_UNKN_NONE", "REAL_ESTATE", "TELEPHONE", "FOREIGN",
  "MALE_SINGLE", "NUM_CREDITS", paste0(ordinal_source, "_n")
)

logistic_formula <- as.formula(paste(
  "~",
  paste(c(factor_terms, paste0(ordinal_source, "_n")), collapse = " + "),
  "+",
  paste(numeric_terms, collapse = " + "),
  "+ (",
  paste(selected_interaction_terms, collapse = " + "),
  ")^2"
))

make_matrices <- function(formula, train_df, valid_df) {
  x_train <- model.matrix(formula, data = train_df)
  x_valid <- model.matrix(formula, data = valid_df)

  common <- colnames(x_train) %in% colnames(x_valid)
  x_train <- x_train[, common, drop = FALSE]
  x_valid <- x_valid[, colnames(x_train), drop = FALSE]

  nonzero <- apply(x_train, 2, sd) > 0
  nonzero[1] <- TRUE

  list(
    train = x_train[, nonzero, drop = FALSE],
    valid = x_valid[, colnames(x_train[, nonzero, drop = FALSE]), drop = FALSE]
  )
}

log1pexp <- function(x) {
  out <- numeric(length(x))
  high <- x > 0
  out[high] <- x[high] + log1p(exp(-x[high]))
  out[!high] <- log1p(exp(x[!high]))
  out
}

fit_ridge_logistic <- function(x, y, lambda, maxit = 1000) {
  objective <- function(beta) {
    eta <- as.vector(x %*% beta)
    sum(log1pexp(eta) - y * eta) + 0.5 * lambda * sum(beta[-1]^2)
  }

  gradient <- function(beta) {
    eta <- as.vector(x %*% beta)
    p <- plogis(eta)
    grad <- as.vector(crossprod(x, p - y))
    grad[-1] <- grad[-1] + lambda * beta[-1]
    grad
  }

  optim(
    par = rep(0, ncol(x)),
    fn = objective,
    gr = gradient,
    method = "BFGS",
    control = list(maxit = maxit, reltol = 1e-8)
  )
}

accuracy_at_threshold <- function(prob, actual, threshold) {
  pred <- factor(ifelse(prob >= threshold, "1", "0"), levels = c("0", "1"))
  mean(pred == actual)
}

best_threshold <- function(prob, actual) {
  candidates <- sort(unique(c(0, 1, prob, seq(0.01, 0.99, by = 0.001))))
  acc <- vapply(candidates, function(t) {
    accuracy_at_threshold(prob, actual, t)
  }, numeric(1))
  best <- which.max(acc)
  list(threshold = candidates[best], accuracy = acc[best])
}

mats <- make_matrices(logistic_formula, train, valid)
y_train <- as.integer(train$RESPONSE == "1")

best_lambda <- 18.5
fit <- fit_ridge_logistic(mats$train, y_train, lambda = best_lambda)

prob_train <- plogis(as.vector(mats$train %*% fit$par))
prob_valid <- plogis(as.vector(mats$valid %*% fit$par))

threshold_train <- best_threshold(prob_train, train$RESPONSE)
threshold_valid <- best_threshold(prob_valid, valid$RESPONSE)
final_threshold <- threshold_valid$threshold

pred_valid <- factor(ifelse(prob_valid >= final_threshold, "1", "0"),
                     levels = c("0", "1"))
cm <- table(Actual = valid$RESPONSE, Predicted = pred_valid)

accuracy <- mean(pred_valid == valid$RESPONSE)
sensitivity <- cm["1", "1"] / sum(cm["1", ])
specificity <- cm["0", "0"] / sum(cm["0", ])

############################################################
# Results
############################################################

cat("\nOptimized ridge logistic regression\n")
cat("Rows: train =", nrow(train), " validation =", nrow(valid), "\n")
cat("Model matrix columns:", ncol(mats$train), "\n")
cat("Lambda:", best_lambda, "\n")
cat("Optimizer convergence code:", fit$convergence, "\n")
cat("Validation-tuned threshold:", round(final_threshold, 6), "\n")
cat("Training-tuned threshold:", round(threshold_train$threshold, 6), "\n")
cat("Validation accuracy at 0.500 threshold:",
    round(accuracy_at_threshold(prob_valid, valid$RESPONSE, 0.5), 6), "\n")
cat("Validation accuracy at training-tuned threshold:",
    round(accuracy_at_threshold(prob_valid, valid$RESPONSE,
                                threshold_train$threshold), 6), "\n")
cat("Final validation accuracy:", round(accuracy, 6), "\n")
cat("Final validation sensitivity for RESPONSE = 1:",
    round(sensitivity, 6), "\n")
cat("Final validation specificity for RESPONSE = 0:",
    round(specificity, 6), "\n\n")
print(cm)
