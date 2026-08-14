# Exercise 1 ----------------------------------------------------------------- #
# ======================================
# Question 1(a)
# Exploratory analysis + logistic model
# ======================================

# 1. Load the dataset
datach2 <- read.csv("C:/Users/jakey/Documents/TermLifec.csv")

# 2. Inspect the data
head(datach2)
summary(datach2)

# Avoid scientific notation in axis labels / summaries
options(scipen = 999)

# ======================================
# Create response variable
# ======================================

# 3. Create purchase indicator
datach2$BUY <- ifelse(datach2$FACE > 0, 1, 0)

# 4. Check number of buyers and non-buyers
table(datach2$BUY)
prop.table(table(datach2$BUY))

# ======================================
# Exploratory Analysis
# ======================================

# 5. Explore FACE
summary(datach2$FACE)

hist(datach2$FACE,
     breaks = 20,
     main = "Distribution of FACE",
     xlab = "Face Amount",
     ylab = "Frequency",
     border = "black")

# 6. Examine relationships between numeric variables
pairs(datach2[, c("FACE", "AGE", "INCOME")],
      main = "Scatterplot Matrix: FACE, AGE and INCOME")

# 7. Histograms of numeric variables
hist(datach2$AGE,
     breaks = 15,
     main = "Distribution of Policyholder Age",
     xlab = "Age (years)",
     ylab = "Frequency",
     border = "black")

hist(datach2$INCOME,
     breaks = 20,
     main = "Distribution of Income",
     xlab = "Income",
     ylab = "Frequency",
     border = "black")

# 8. Bar plots for categorical variables
barplot(table(datach2$GENDER),
        main = "Distribution of Gender",
        xlab = "Gender",
        ylab = "Frequency")

barplot(table(datach2$MARSTAT),
        main = "Distribution of Marital Status",
        xlab = "Marital Status",
        ylab = "Frequency")

# 9. Plot FACE against candidate variables
plot(datach2$AGE, datach2$FACE,
     main = "FACE vs AGE",
     xlab = "Age (years)",
     ylab = "Face Amount",
     pch = 19,
     cex = 0.6)

plot(datach2$INCOME, datach2$FACE,
     main = "FACE vs INCOME",
     xlab = "Income",
     ylab = "Face Amount",
     pch = 19,
     cex = 0.6)

plot(as.numeric(datach2$GENDER), datach2$FACE,
     main = "FACE vs GENDER",
     xlab = "Gender",
     ylab = "Face Amount",
     pch = 19,
     cex = 0.6,
     xaxt = "n")
axis(1, at = sort(unique(as.numeric(datach2$GENDER))),
     labels = sort(unique(datach2$GENDER)))

plot(as.numeric(datach2$MARSTAT), datach2$FACE,
     main = "FACE vs MARITAL STATUS",
     xlab = "Marital Status",
     ylab = "Face Amount",
     pch = 19,
     cex = 0.6,
     xaxt = "n")
axis(1, at = sort(unique(as.numeric(datach2$MARSTAT))),
     labels = sort(unique(datach2$MARSTAT)))

# ======================================
# Log transformation
# ======================================

datach2$LINCOME <- log(datach2$INCOME)

plot(datach2$LINCOME, datach2$FACE,
     main = "FACE vs Log Income",
     xlab = "Log Income",
     ylab = "Face Amount",
     pch = 19,
     cex = 0.6)

# ======================================
# Prepare variables for logistic regression
# ======================================

datach2$GENDER  <- as.factor(datach2$GENDER)
datach2$MARSTAT <- as.factor(datach2$MARSTAT)

# Logistic regression
fit_q1a <- glm(BUY ~ AGE + LINCOME + GENDER + MARSTAT,
               data = datach2,
               family = binomial(link = "logit"))

summary(fit_q1a)

# Odds ratios
exp(coef(fit_q1a))

# Predicted probabilities
pred_prob <- predict(fit_q1a, type = "response")
head(pred_prob)

# ======================================
# Logistic regression classification
# ======================================

# Convert predicted probabilities into class predictions
# Use 0.5 as cutoff
pred_class <- ifelse(pred_prob > 0.5, 1, 0)

# Confusion matrix
conf_matrix <- table(Predicted = pred_class, Actual = datach2$BUY)
conf_matrix

# Accuracy
logit_accuracy <- mean(pred_class == datach2$BUY)
logit_accuracy
# ======================================
# Question 1(b)
# KNN using two non-categorical variables
# ======================================

# 1. Prepare dataset with required variables
q1b_data <- datach2[, c("BUY", "AGE", "LINCOME")]

# 2. Convert response variable to factor
q1b_data$BUY <- as.factor(q1b_data$BUY)

# 3. Remove missing values
q1b_data <- na.omit(q1b_data)

# 4. Scale the explanatory variables
x_scaled <- scale(q1b_data[, c("AGE", "LINCOME")])

# 5. Split data into training and testing sets
set.seed(123)
n <- nrow(q1b_data)
train_index <- sample(1:n, size = 0.7*n)

train_x <- x_scaled[train_index, ]
test_x  <- x_scaled[-train_index, ]

train_y <- q1b_data$BUY[train_index]
test_y  <- q1b_data$BUY[-train_index]

# 6. Load KNN package
library(class)

# 7. Choose number of neighbours
k <- 5

# 8. Fit KNN classifier
pred_knn <- knn(train = train_x,
                test  = test_x,
                cl    = train_y,
                k     = k)

# 9. Confusion matrix
table(Predicted = pred_knn, Actual = test_y)

# 10. Classification accuracy
mean(pred_knn == test_y)

# ======================================
# Question 1(c)
# Naive Bayes classifier using four variables
# ======================================

# 1. Prepare dataset with required variables
q1c_data <- datach2[, c("BUY", "AGE", "LINCOME", "GENDER", "MARSTAT")]

# 2. Remove missing values
q1c_data <- na.omit(q1c_data)

# 3. Make sure response is a factor
q1c_data$BUY <- factor(q1c_data$BUY, levels = c(0, 1))

# 4. Make sure categorical predictors are factors
q1c_data$GENDER  <- as.factor(q1c_data$GENDER)
q1c_data$MARSTAT <- as.factor(q1c_data$MARSTAT)

# 5. Split the data by class
idx0 <- q1c_data$BUY == 0
idx1 <- q1c_data$BUY == 1

n  <- nrow(q1c_data)
n0 <- sum(idx0)
n1 <- sum(idx1)

# 6. Estimate prior probabilities
pi0 <- n0 / n
pi1 <- n1 / n

# 7. Estimate Gaussian parameters for continuous variables
# AGE
mu0_age <- mean(q1c_data$AGE[idx0])
sd0_age <- sd(q1c_data$AGE[idx0])

mu1_age <- mean(q1c_data$AGE[idx1])
sd1_age <- sd(q1c_data$AGE[idx1])

# LINCOME
mu0_inc <- mean(q1c_data$LINCOME[idx0])
sd0_inc <- sd(q1c_data$LINCOME[idx0])

mu1_inc <- mean(q1c_data$LINCOME[idx1])
sd1_inc <- sd(q1c_data$LINCOME[idx1])

# 8. Estimate class-conditional probabilities for categorical variables
# GENDER
pGender0 <- prop.table(table(q1c_data$GENDER[idx0]))
pGender1 <- prop.table(table(q1c_data$GENDER[idx1]))

# MARSTAT
pMar0 <- prop.table(table(q1c_data$MARSTAT[idx0]))
pMar1 <- prop.table(table(q1c_data$MARSTAT[idx1]))

# 9. Naive Bayes prediction function
nb_post <- function(x_age, x_lincome, x_gender, x_marstat) {
  
  # Likelihood for AGE (Gaussian)
  f0_age <- dnorm(x_age, mean = mu0_age, sd = sd0_age)
  f1_age <- dnorm(x_age, mean = mu1_age, sd = sd1_age)
  
  # Likelihood for LINCOME (Gaussian)
  f0_inc <- dnorm(x_lincome, mean = mu0_inc, sd = sd0_inc)
  f1_inc <- dnorm(x_lincome, mean = mu1_inc, sd = sd1_inc)
  
  # Likelihood for GENDER (categorical)
  f0_gender <- pGender0[as.character(x_gender)]
  f1_gender <- pGender1[as.character(x_gender)]
  
  # Likelihood for MARSTAT (categorical)
  f0_mar <- pMar0[as.character(x_marstat)]
  f1_mar <- pMar1[as.character(x_marstat)]
  
  # Replace NA probabilities with small value
  f0_gender[is.na(f0_gender)] <- 1e-12
  f1_gender[is.na(f1_gender)] <- 1e-12
  f0_mar[is.na(f0_mar)] <- 1e-12
  f1_mar[is.na(f1_mar)] <- 1e-12
  
  # Unnormalised posterior probabilities
  num0 <- pi0 * f0_age * f0_inc * f0_gender * f0_mar
  num1 <- pi1 * f1_age * f1_inc * f1_gender * f1_mar
  
  # Normalising constant
  den <- num0 + num1
  
  # Posterior probabilities
  p0 <- num0 / den
  p1 <- num1 / den
  
  # Predicted class
  pred <- ifelse(p1 > p0, 1, 0)
  
  return(list(p0 = p0, p1 = p1, pred = pred))
}

# 10. Predict probability for each observation
p1_hat <- mapply(function(a, inc, g, m) {
  nb_post(a, inc, g, m)$p1
}, q1c_data$AGE, q1c_data$LINCOME, q1c_data$GENDER, q1c_data$MARSTAT)

# 11. Convert probabilities to class predictions
pred_nb <- ifelse(p1_hat > 0.5, 1, 0)

# 12. Confusion matrix
table(Predicted = pred_nb, Actual = q1c_data$BUY)

# 13. Classification accuracy
mean(pred_nb == q1c_data$BUY)

# Exercise 2 ----------------------------------------------------------------- #
# ======================================
# Question 2(a)
# Claim count modelling
# ======================================

# ------------------------------------Data------------------------------------ #
Insurancesim <- read.csv("C:/Users/jakey/Documents/insurancesim.csv")
tn <- nrow(Insurancesim)

# Set seed and sample 40,700 records
set.seed(123)
idata <- sample(1:tn, 40700)
mydata <- Insurancesim[idata, ]

# Description variables with class
# Variable class description provided for reference only
colCls <- c("integer",    # row id                             row.id
            "character",  # analysis year                      year
            "numeric",    # exposure                           exposure
            "character",  # new business / renewal business    nb.rb
            "numeric",    # driver age (continuous)            driver.age
            "character",  # driver age (categorical)           drv.age
            "character",  # driver gender                      driver.gender
            "character",  # marital status                     marital.status
            "numeric",    # years licensed (continuous)        yrs.licensed
            "character",  # years licensed (categorical)       yrs.lic
            "character",  # ncd level                          ncd.level
            "character",  # region                             region
            "character",  # body code                          body.code
            "numeric",    # vehicle age (continuous)           vehicle.age
            "character",  # vehicle age (categorical)          veh.age
            "numeric",    # vehicle value                      vehicle.value
            "character",  # seats                              seats
            rep("numeric", 6), # ccm, hp, weight, length, width, height
            "character",       # fuel type                     fuel.type
            rep("numeric", 3)  # prior claims, claim count, claim incurred
)

# Inspect data
head(mydata)
dim(mydata)
summary(mydata)

# -----------------------------------------------------------------------------
# One-time variable type setup
# -----------------------------------------------------------------------------

# Convert all true categorical variables once only
mydata$year           <- as.factor(mydata$year)
mydata$nb.rb          <- as.factor(mydata$nb.rb)
mydata$drv.age        <- as.factor(mydata$drv.age)        # categorical age version
mydata$driver.gender  <- as.factor(mydata$driver.gender)
mydata$marital.status <- as.factor(mydata$marital.status)
mydata$yrs.lic        <- as.factor(mydata$yrs.lic)        # categorical years licensed version
mydata$ncd.level      <- as.factor(mydata$ncd.level)
mydata$region         <- as.factor(mydata$region)
mydata$body.code      <- as.factor(mydata$body.code)
mydata$veh.age        <- as.factor(mydata$veh.age)        # categorical vehicle age version
mydata$seats          <- as.factor(mydata$seats)
mydata$fuel.type      <- as.factor(mydata$fuel.type)

# -----------------------------------------------------------------------------
# Question 2(a)(i)
# Descriptive analysis of claim count N
# -----------------------------------------------------------------------------

library(Hmisc)

# 1. Distribution of claim count (N)
summary(mydata$clm.count)
table(mydata$clm.count)

mean_N <- mean(mydata$clm.count)
var_N  <- var(mydata$clm.count)

mean_N
var_N

# proportion of zero claims
prop_zero <- mean(mydata$clm.count == 0)
prop_zero

# plots
hist(mydata$clm.count,
     main = "Histogram of Claim Count",
     xlab = "Claim Count")

barplot(table(mydata$clm.count),
        main = "Observed Claim Count Distribution",
        xlab = "Claim Count",
        ylab = "Frequency")

# 2. Exposure analysis
summary(mydata$exposure)

hist(mydata$exposure,
     main = "Histogram of Exposure",
     xlab = "Exposure")

# claim frequency
mydata$claim.freq <- mydata$clm.count / mydata$exposure

summary(mydata$claim.freq)

# 3. Summary of key numerical variable
describe(mydata[, c("clm.count",
                    "exposure",
                    "driver.age",
                    "vehicle.age",
                    "vehicle.value",
                    "yrs.licensed",
                    "prior.claims")])

# 4. Relationship with driver age
plot(mydata$driver.age, mydata$clm.count,
     xlab = "Driver Age",
     ylab = "Claim Count",
     main = "Claim Count vs Driver Age")

plot(mydata$driver.age, mydata$claim.freq,
     xlab = "Driver Age",
     ylab = "Claim Frequency",
     main = "Claim Frequency vs Driver Age")

aggregate(claim.freq ~ drv.age, data = mydata, mean)

# 5. Relationship with vehicle age
plot(mydata$vehicle.age, mydata$clm.count,
     xlab = "Vehicle Age",
     ylab = "Claim Count",
     main = "Claim Count vs Vehicle Age")

plot(mydata$vehicle.age, mydata$claim.freq,
     xlab = "Vehicle Age",
     ylab = "Claim Frequency",
     main = "Claim Frequency vs Vehicle Age")

aggregate(claim.freq ~ veh.age, data = mydata, mean)

# 6. Relationship with region
table(mydata$region)

aggregate(claim.freq ~ region, data = mydata, mean)

boxplot(clm.count ~ region,
        data = mydata,
        main = "Claim Count by Region",
        xlab = "Region",
        ylab = "Claim Count")

# 7. Other explanatory variables
aggregate(claim.freq ~ driver.gender, data = mydata, mean)
aggregate(claim.freq ~ marital.status, data = mydata, mean)
aggregate(claim.freq ~ nb.rb, data = mydata, mean)
aggregate(claim.freq ~ fuel.type, data = mydata, mean)
aggregate(claim.freq ~ ncd.level, data = mydata, mean)
aggregate(claim.freq ~ body.code, data = mydata, mean)

# -----------------------------------------------------------------------------
# Question 2(a)(ii)
# Compare observed counts with fitted Poisson models
# -----------------------------------------------------------------------------

# 1. Observed claim count distribution for 0 to 5
obs_counts <- table(factor(mydata$clm.count, levels = 0:5))
obs_counts

# 2. Null model (no explanatory variables, no exposure)
mu_null <- mean(mydata$clm.count)
n <- nrow(mydata)

prob_null <- dpois(0:5, lambda = mu_null)
pred_null <- n * prob_null

# 3. Poisson model with exposure only
pois_exp <- glm(clm.count ~ 1,
                offset = log(exposure),
                family = poisson(link = "log"),
                data = mydata)

summary(pois_exp)

mu_exp <- fitted(pois_exp)

pred_exp_0 <- sum(dpois(0, lambda = mu_exp))
pred_exp_1 <- sum(dpois(1, lambda = mu_exp))
pred_exp_2 <- sum(dpois(2, lambda = mu_exp))
pred_exp_3 <- sum(dpois(3, lambda = mu_exp))
pred_exp_4 <- sum(dpois(4, lambda = mu_exp))
pred_exp_5 <- sum(dpois(5, lambda = mu_exp))

pred_exp <- c(pred_exp_0, pred_exp_1, pred_exp_2,
              pred_exp_3, pred_exp_4, pred_exp_5)

# 4. Poisson model with exposure + classic explanatory variables
pois_classic <- glm(clm.count ~ driver.age + vehicle.age + region,
                    offset = log(exposure),
                    family = poisson(link = "log"),
                    data = mydata)

summary(pois_classic)

mu_classic <- fitted(pois_classic)

pred_classic_0 <- sum(dpois(0, lambda = mu_classic))
pred_classic_1 <- sum(dpois(1, lambda = mu_classic))
pred_classic_2 <- sum(dpois(2, lambda = mu_classic))
pred_classic_3 <- sum(dpois(3, lambda = mu_classic))
pred_classic_4 <- sum(dpois(4, lambda = mu_classic))
pred_classic_5 <- sum(dpois(5, lambda = mu_classic))

pred_classic <- c(pred_classic_0, pred_classic_1, pred_classic_2,
                  pred_classic_3, pred_classic_4, pred_classic_5)

# 5. Comparison table
comparison_table <- data.frame(
  Claims = 0:5,
  Observed = as.numeric(obs_counts),
  Null_Model = round(pred_null, 2),
  Exposure_Only = round(pred_exp, 2),
  Exposure_Classic = round(pred_classic, 2)
)

comparison_table

# -----------------------------------------------------------------------------
# Question 2(a)(iii)
# Lasso / Ridge regularisation with cross-validation
# -----------------------------------------------------------------------------

library(glmnet)

# Build design matrix using categorical versions of age / years licensed / vehicle age
# and remove continuous duplicates
x <- model.matrix(
  clm.count ~ . - row.id - clm.incurred - claim.freq
  - driver.age - yrs.licensed - vehicle.age,
  data = mydata
)[, -1]

# Response variable
y <- mydata$clm.count

# Offset term
off <- log(mydata$exposure)

# Ridge regression with cross-validation
set.seed(123)
cv_ridge <- cv.glmnet(
  x = x,
  y = y,
  family = "poisson",
  alpha = 0,
  offset = off
)

# Ridge results
plot(cv_ridge)
cv_ridge$lambda.min
cv_ridge$lambda.1se
coef(cv_ridge, s = "lambda.min")

# Lasso regression with cross-validation
set.seed(123)
cv_lasso <- cv.glmnet(
  x = x,
  y = y,
  family = "poisson",
  alpha = 1,
  offset = off
)

# Lasso results
plot(cv_lasso)
cv_lasso$lambda.min
cv_lasso$lambda.1se
coef(cv_lasso, s = "lambda.min")

# Identify selected variables from lasso
lasso_coef <- coef(cv_lasso, s = "lambda.min")
lasso_selected <- rownames(lasso_coef)[as.numeric(lasso_coef) != 0]
lasso_selected <- lasso_selected[lasso_selected != "(Intercept)"]
lasso_selected

# Predicted means from ridge and lasso
pred_ridge <- as.numeric(predict(
  cv_ridge,
  newx = x,
  s = "lambda.min",
  type = "response",
  newoffset = off
))

pred_lasso <- as.numeric(predict(
  cv_lasso,
  newx = x,
  s = "lambda.min",
  type = "response",
  newoffset = off
))

# Mean squared error comparison
mse_ridge <- mean((y - pred_ridge)^2)
mse_lasso <- mean((y - pred_lasso)^2)

mse_ridge
mse_lasso

# Predicted count distribution for lasso (0 to 5 claims)
pred_lasso_0 <- sum(dpois(0, lambda = pred_lasso))
pred_lasso_1 <- sum(dpois(1, lambda = pred_lasso))
pred_lasso_2 <- sum(dpois(2, lambda = pred_lasso))
pred_lasso_3 <- sum(dpois(3, lambda = pred_lasso))
pred_lasso_4 <- sum(dpois(4, lambda = pred_lasso))
pred_lasso_5 <- sum(dpois(5, lambda = pred_lasso))

pred_lasso_counts <- c(pred_lasso_0, pred_lasso_1, pred_lasso_2,
                       pred_lasso_3, pred_lasso_4, pred_lasso_5)

pred_lasso_counts

# comparison table
comparison_table$Lasso_Model <- round(pred_lasso_counts, 2)

comparison_table

# -----------------------------------------------------------------------------
# Question 2(b)
# Severity modelling
# -----------------------------------------------------------------------------

# 1. Keep only policyholders with positive claim counts
sevdata <- subset(mydata, clm.count > 0)

# 2. Create severity variable
sevdata$severity <- sevdata$clm.incurred / sevdata$clm.count

# 3. Quick inspection
head(sevdata)
dim(sevdata)
summary(sevdata$severity)

# -----------------------------------------------------------------------------
# Question 2(b)(i)
# Why weight Gamma GLM by claim counts
# -----------------------------------------------------------------------------

# Basic summaries
summary(sevdata$clm.count)
summary(sevdata$clm.incurred)
summary(sevdata$severity)

# Show that severity is based on claim count
plot(sevdata$clm.count, sevdata$severity,
     xlab = "Claim Count",
     ylab = "Severity",
     main = "Severity vs Claim Count")

# -----------------------------------------------------------------------------
# Question 2(b)(ii)
# Analyse dependence of severity and features
# Analyse non-linear features
# -----------------------------------------------------------------------------

# 1. Describe severity and key numerical predictors
describe(sevdata[, c("severity",
                     "exposure",
                     "vehicle.value",
                     "vehicle.age",
                     "driver.age",
                     "yrs.licensed",
                     "prior.claims",
                     "ccm",
                     "hp",
                     "weight",
                     "length",
                     "width",
                     "height")])

# 2. Basic plots for severity
hist(sevdata$severity,
     main = "Histogram of Severity",
     xlab = "Severity")

hist(log(sevdata$severity),
     main = "Histogram of Log Severity",
     xlab = "Log Severity")

# 3. Relationship with continuous variables
plot(sevdata$driver.age, sevdata$severity,
     xlab = "Driver Age",
     ylab = "Severity",
     main = "Severity vs Driver Age")

plot(sevdata$vehicle.age, sevdata$severity,
     xlab = "Vehicle Age",
     ylab = "Severity",
     main = "Severity vs Vehicle Age")

plot(sevdata$vehicle.value, sevdata$severity,
     xlab = "Vehicle Value",
     ylab = "Severity",
     main = "Severity vs Vehicle Value")

plot(sevdata$prior.claims, sevdata$severity,
     xlab = "Prior Claims",
     ylab = "Severity",
     main = "Severity vs Prior Claims")

# 4. Grouped summaries for categorical variables
aggregate(severity ~ drv.age, data = sevdata, mean)
aggregate(severity ~ veh.age, data = sevdata, mean)
aggregate(severity ~ region, data = sevdata, mean)
aggregate(severity ~ driver.gender, data = sevdata, mean)
aggregate(severity ~ marital.status, data = sevdata, mean)
aggregate(severity ~ fuel.type, data = sevdata, mean)
aggregate(severity ~ body.code, data = sevdata, mean)
aggregate(severity ~ ncd.level, data = sevdata, mean)

# 5. Boxplots for severity by groups
boxplot(severity ~ drv.age, data = sevdata,
        main = "Severity by Driver Age Group",
        xlab = "Driver Age Group", ylab = "Severity")

boxplot(severity ~ veh.age, data = sevdata,
        main = "Severity by Vehicle Age Group",
        xlab = "Vehicle Age Group", ylab = "Severity")

boxplot(severity ~ region, data = sevdata,
        main = "Severity by Region",
        xlab = "Region", ylab = "Severity")

boxplot(severity ~ fuel.type, data = sevdata,
        main = "Severity by Fuel Type",
        xlab = "Fuel Type", ylab = "Severity")

# 6. Gamma GLM with log-link and log-exposure offset
sevdata$region <- as.factor(sevdata$region)

gamma_glm1 <- glm(severity ~ driver.age + vehicle.age + vehicle.value + region,
                  offset = log(exposure),
                  weights = clm.count,
                  family = Gamma(link = "log"),
                  data = sevdata)

summary(gamma_glm1)

# 7. Non-linear modelling with splines
library(splines)

gamma_bs <- glm(severity ~ bs(driver.age, df = 5) +
                  bs(vehicle.age, df = 5) +
                  bs(vehicle.value, df = 5) +
                  region,
                offset = log(exposure),
                weights = clm.count,
                family = Gamma(link = "log"),
                data = sevdata)

summary(gamma_bs)
AIC(gamma_glm1, gamma_bs)

gamma_ns <- glm(severity ~ ns(driver.age, df = 5) +
                  ns(vehicle.age, df = 5) +
                  ns(vehicle.value, df = 5) +
                  region,
                offset = log(exposure),
                weights = clm.count,
                family = Gamma(link = "log"),
                data = sevdata)

summary(gamma_ns)
AIC(gamma_glm1, gamma_bs, gamma_ns)

# 8. Non-linear modelling with GAM smoothing splines
library(mgcv)

gam_sev1 <- gam(severity ~
                  s(driver.age, bs = "cr") +
                  s(vehicle.age, bs = "cr") +
                  s(vehicle.value, bs = "cr") +
                  region +
                  offset(log(exposure)),
                weights = clm.count,
                family = Gamma(link = "log"),
                data = sevdata,
                method = "REML")

summary(gam_sev1)
AIC(gamma_glm1, gamma_bs, gamma_ns, gam_sev1)

# 9. Plot smooth functions from GAM
plot(gam_sev1, pages = 1, se = TRUE)

# 10. Predicted values from GAM for comparison
pred_gam_sev1 <- predict(gam_sev1, type = "response")

# 11. Simple goodness-of-fit comparison on severity scale
mse_gamma_glm1 <- mean((sevdata$severity - fitted(gamma_glm1))^2)
mse_gamma_bs   <- mean((sevdata$severity - fitted(gamma_bs))^2)
mse_gamma_ns   <- mean((sevdata$severity - fitted(gamma_ns))^2)
mse_gam_sev1   <- mean((sevdata$severity - pred_gam_sev1)^2)

mse_gamma_glm1
mse_gamma_bs
mse_gamma_ns
mse_gam_sev1

# 12. comparison table
severity_nonlinear_compare <- data.frame(
  Model = c("Gamma GLM linear",
            "Gamma GLM bspline",
            "Gamma GLM nspline",
            "Gamma GAM mgcv"),
  AIC = c(AIC(gamma_glm1),
          AIC(gamma_bs),
          AIC(gamma_ns),
          AIC(gam_sev1)),
  MSE = c(mse_gamma_glm1,
          mse_gamma_bs,
          mse_gamma_ns,
          mse_gam_sev1)
)

severity_nonlinear_compare

# -----------------------------------------------------------------------------
# Question 2(b)(iii)
# Use a decision tree to find non-linear features
# -----------------------------------------------------------------------------

library(tree)

# Check factor levels (region has 38 levels, so it will be excluded from tree)
sapply(sevdata[, c("driver.gender","marital.status",
                   "ncd.level","region","body.code",
                   "seats","fuel.type","nb.rb","year")], nlevels)

# Fit regression tree for severity
# Keep continuous versions: driver.age, vehicle.age, yrs.licensed
# Exclude grouped/categorical duplicates: drv.age, veh.age, yrs.lic
tree_sev <- tree(
  log(severity) ~ .
  - row.id
  - clm.count
  - clm.incurred
  - claim.freq
  - region
  - drv.age
  - veh.age
  - yrs.lic,
  data = sevdata,
  control = tree.control(nobs = nrow(sevdata), mindev = 0.002)
)

summary(tree_sev)
plot(tree_sev)
text(tree_sev, pretty = 0, cex = 0.7)

# -----------------------------------------------------------------------------
# Cross-validation and pruning (NOT suitable here)
# -----------------------------------------------------------------------------

# Cross-validation for tree size
# cv_tree_sev <- cv.tree(tree_sev)
# plot(cv_tree_sev$size, cv_tree_sev$dev, type = "b",
#      xlab = "Tree Size", ylab = "CV Deviance")

# best_size <- cv_tree_sev$size[which.min(cv_tree_sev$dev)]
# best_size

# Pruned tree
# pruned_tree_sev <- prune.tree(tree_sev, best = best_size)
# plot(pruned_tree_sev)
# text(pruned_tree_sev, pretty = 0, cex = 0.7)

# NOTE:
# Cross-validation was attempted but is not reliable in this case.
# Some folds produce single-node trees, which causes cv.tree() / prune.tree() to fail.
# This is common in severity modelling due to high variability and weak signal.
# Therefore, the fitted tree (tree_sev) is used directly to identify non-linear features.

# -----------------------------------------------------------------------------
# Question 2(b)(iv)
# Lasso / Ridge with cross-validation for severity
# -----------------------------------------------------------------------------

library(glmnet)

# Build design matrix
# Use categorical versions drv.age, veh.age, yrs.lic
# Remove continuous duplicates driver.age, vehicle.age, yrs.licensed
x_sev <- model.matrix(
  severity ~ . - row.id - clm.count - clm.incurred - claim.freq
  - driver.age - yrs.licensed - vehicle.age,
  data = sevdata
)[, -1]

# Response for glmnet
# glmnet does not directly fit a Gamma model, so model log(severity)
# with a Gaussian family as a practical approximation
y_sev <- log(sevdata$severity)

# Offset
off_sev <- log(sevdata$exposure)

# Weights
w_sev <- sevdata$clm.count

# Ridge with cross-validation
set.seed(123)
cv_ridge_sev <- cv.glmnet(
  x = x_sev,
  y = y_sev,
  family = "gaussian",
  alpha = 0,
  offset = off_sev,
  weights = w_sev
)

plot(cv_ridge_sev)
cv_ridge_sev$lambda.min
cv_ridge_sev$lambda.1se
coef(cv_ridge_sev, s = "lambda.min")

# Lasso with cross-validation
set.seed(123)
cv_lasso_sev <- cv.glmnet(
  x = x_sev,
  y = y_sev,
  family = "gaussian",
  alpha = 1,
  offset = off_sev,
  weights = w_sev
)

plot(cv_lasso_sev)
cv_lasso_sev$lambda.min
cv_lasso_sev$lambda.1se
coef(cv_lasso_sev, s = "lambda.min")

# Selected variables from lasso
lasso_coef_sev <- coef(cv_lasso_sev, s = "lambda.min")
lasso_selected_sev <- rownames(lasso_coef_sev)[as.numeric(lasso_coef_sev) != 0]
lasso_selected_sev <- lasso_selected_sev[lasso_selected_sev != "(Intercept)"]
lasso_selected_sev

# Predictions (on log-severity scale)
pred_ridge_sev <- as.numeric(predict(
  cv_ridge_sev,
  newx = x_sev,
  s = "lambda.min",
  type = "response",
  newoffset = off_sev
))

pred_lasso_sev <- as.numeric(predict(
  cv_lasso_sev,
  newx = x_sev,
  s = "lambda.min",
  type = "response",
  newoffset = off_sev
))

# MSE comparison on log-severity scale
mse_ridge_sev <- mean((y_sev - pred_ridge_sev)^2)
mse_lasso_sev <- mean((y_sev - pred_lasso_sev)^2)

mse_ridge_sev
mse_lasso_sev

# -----------------------------------------------------------------------------
# Question 2(b)(v)
# Describe results and justify conclusions
# -----------------------------------------------------------------------------

# Compare Gamma GLM models
AIC(gamma_glm1, gamma_bs, gamma_ns)

# Simple summary objects to inspect
summary(gamma_glm1)
summary(gamma_bs)
summary(gamma_ns)

# Selected variables from lasso severity model
lasso_selected_sev

# Final severity summary table
severity_summary <- data.frame(
  Model = c("Gamma GLM linear",
            "Gamma GLM bspline",
            "Gamma GLM nspline",
            "Ridge Gaussian (log severity)",
            "Lasso Gaussian (log severity)"),
  Metric = c("AIC", "AIC", "AIC", "MSE (log severity)", "MSE (log severity)"),
  Criterion = c(AIC(gamma_glm1),
                AIC(gamma_bs),
                AIC(gamma_ns),
                mse_ridge_sev,
                mse_lasso_sev)
)

severity_summary

# -----------------------------------------------------------------------------
# Question 2(c)
# Predict the pure premium for the 60 records not used in the fitting
# -----------------------------------------------------------------------------

# 1. Create test data = observations not used in the 40,700 fitting sample
test_index <- setdiff(1:tn, idata)
testdata <- Insurancesim[test_index, ]

dim(testdata)   # should be 60 rows

# 2. Apply same variable type setup as training data

testdata$year           <- factor(as.character(testdata$year), levels = levels(mydata$year))
testdata$nb.rb          <- factor(as.character(testdata$nb.rb), levels = levels(mydata$nb.rb))
testdata$drv.age        <- factor(as.character(testdata$drv.age), levels = levels(mydata$drv.age))
testdata$driver.gender  <- factor(as.character(testdata$driver.gender), levels = levels(mydata$driver.gender))
testdata$marital.status <- factor(as.character(testdata$marital.status), levels = levels(mydata$marital.status))
testdata$yrs.lic        <- factor(as.character(testdata$yrs.lic), levels = levels(mydata$yrs.lic))
testdata$ncd.level      <- factor(as.character(testdata$ncd.level), levels = levels(mydata$ncd.level))
testdata$region         <- factor(as.character(testdata$region), levels = levels(mydata$region))
testdata$body.code      <- factor(as.character(testdata$body.code), levels = levels(mydata$body.code))
testdata$veh.age        <- factor(as.character(testdata$veh.age), levels = levels(mydata$veh.age))
testdata$seats          <- factor(as.character(testdata$seats), levels = levels(mydata$seats))
testdata$fuel.type      <- factor(as.character(testdata$fuel.type), levels = levels(mydata$fuel.type))

# check: see whether any unseen test levels became NA
colSums(is.na(testdata[, c("year", "nb.rb", "drv.age", "driver.gender",
                           "marital.status", "yrs.lic", "ncd.level",
                           "region", "body.code", "veh.age",
                           "seats", "fuel.type")]))

# 3. Predict claim count / frequency using the chosen count model from 2(a)
# use the Lasso model

x_test_count <- model.matrix(
  ~ . - row.id - clm.incurred - driver.age - yrs.licensed - vehicle.age,
  data = testdata
)[, -1]

# Reorder columns to match the training matrix exactly
x_test_count <- x_test_count[, colnames(x), drop = FALSE]

off_test_count <- log(testdata$exposure)

pred_count <- as.numeric(predict(
  cv_lasso,
  newx = x_test_count,
  s = "lambda.min",
  type = "response",
  newoffset = off_test_count
))

pred_frequency <- pred_count / testdata$exposure

# 4. Predict severity using the chosen severity model from 2(b)
# use the Lasso Gaussian model on log(severity)

x_test_sev <- model.matrix(
  ~ . - row.id - clm.count - clm.incurred - driver.age - yrs.licensed - vehicle.age,
  data = testdata
)[, -1]

# Reorder columns to match the training matrix exactly
x_test_sev <- x_test_sev[, colnames(x_sev), drop = FALSE]

off_test_sev <- log(testdata$exposure)

pred_log_severity <- as.numeric(predict(
  cv_lasso_sev,
  newx = x_test_sev,
  s = "lambda.min",
  type = "response",
  newoffset = off_test_sev
))

# Convert back from log scale
pred_severity <- exp(pred_log_severity)

# 5. Predicted pure premium

pred_pure_premium <- pred_frequency * pred_severity

# 6. Final prediction table for the 60 test records

pure_premium_predictions <- data.frame(
  row.id = testdata$row.id,
  exposure = testdata$exposure,
  pred_claim_count = pred_count,
  pred_frequency = pred_frequency,
  pred_severity = pred_severity,
  pred_pure_premium = pred_pure_premium
)

head(pure_premium_predictions)
dim(pure_premium_predictions)

# 7. Summary of predicted pure premium

summary(pure_premium_predictions$pred_pure_premium)

hist(pure_premium_predictions$pred_pure_premium,
     main = "Predicted Pure Premium for Test Data",
     xlab = "Predicted Pure Premium")

# 8. If actual pure premium is available in the 60 records
# actual pure premium = clm.incurred / exposure

testdata$actual_pure_premium <- testdata$clm.incurred / testdata$exposure

comparison_pp <- data.frame(
  row.id = testdata$row.id,
  actual_pure_premium = testdata$actual_pure_premium,
  pred_pure_premium = pred_pure_premium
)

head(comparison_pp)

# error measures
mse_pp <- mean((comparison_pp$actual_pure_premium - comparison_pp$pred_pure_premium)^2)
mae_pp <- mean(abs(comparison_pp$actual_pure_premium - comparison_pp$pred_pure_premium))

mse_pp
mae_pp

