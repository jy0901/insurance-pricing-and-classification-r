# Insurance Classification and Pure Premium Modelling in R

This repository contains the data, R code and report for an actuarial data science project on insurance modelling. The project has two main parts: modelling customer purchase behaviour for Term Life Insurance and estimating claim frequency, claim severity and pure premium for property and casualty insurance data.

## Project Overview

The aim of this project is to apply statistical and machine-learning methods to insurance datasets using R.

The first exercise investigates which types of customers purchase Term Life Insurance. A binary purchase indicator is created from the face amount variable, and three classification methods are compared: logistic regression, K-nearest neighbours (KNN), and Naive Bayes.

The second exercise studies property and casualty insurance claims. It models claim count, claim severity and pure premium. Claim frequency is modelled using Poisson regression and regularisation methods, while claim severity is modelled using Gamma GLM and other modelling techniques. The final aim is to estimate pure premiums for hold-out records.

## Files in This Repository

| File                    | Description                                                                                                                                                                                                  |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `TermLifec.csv`         | Dataset used for Exercise 1. It contains customer-level term life insurance data, including variables such as face amount, age, income, gender and marital status.                                           |
| `insurancesim.csv`      | Dataset used for Exercise 2. It contains simulated property and casualty insurance policy records, including exposure, claim count, claim incurred amount and policyholder or vehicle characteristics.       |
| `code.R`                | Main R script for the project. It performs data loading, exploratory analysis, logistic regression, KNN, Naive Bayes, claim count modelling, severity modelling, regularisation and pure premium prediction. |
| `report.pdf`            | Final project report explaining the methodology, results, model comparisons and conclusions.                                                                                                                 |
| `Exercise Question.pdf` | Original exercise brief describing the required tasks for both exercises.                                                                                                                                    |
                                                                                                                                           |
## What the Exercise Does

This project applies actuarial modelling techniques to two insurance problems.

In Exercise 1, the Term Life Insurance dataset is used to understand customer purchase behaviour. A binary variable is created to show whether a customer purchased term life insurance. Logistic regression is used to interpret the effect of customer characteristics, KNN is used as a simple distance-based classifier, and Naive Bayes is used as a probabilistic classification method. The models are compared using confusion matrices and classification accuracy.

In Exercise 2, the project focuses on property and casualty insurance pricing. The claim count variable is analysed first because claim counts are non-negative integers. Poisson regression is used as the baseline model, with exposure included to account for time at risk. Ridge and Lasso regularisation are then used with cross-validation to improve model selection.

The project then models claim severity by considering only policyholders with positive claim counts. Severity is calculated as total incurred claims divided by the number of claims. Gamma GLMs are used for severity modelling, with claim counts used as weights. A decision tree is also used to identify possible non-linear relationships. Finally, claim frequency and claim severity are combined to estimate pure premiums.

## Main Methods Used

* Exploratory data analysis
* Binary response variable construction
* Logistic regression
* K-nearest neighbours classification
* Naive Bayes classification
* Confusion matrix and accuracy comparison
* Claim count analysis
* Poisson regression with exposure offset
* Ridge and Lasso regularisation with cross-validation
* Claim severity modelling
* Gamma GLM with log link
* Decision tree analysis
* Pure premium estimation

## Software

The project is implemented in R. The code uses packages for statistical modelling, classification, regularisation, data analysis and visualisation.

## Main Learning Outcomes

This project demonstrates how statistical and machine-learning techniques can be applied to practical actuarial insurance problems. It shows how customer characteristics can be used to model insurance purchase behaviour and how claim frequency and severity modelling can be combined to estimate pure premium.

The project also highlights the importance of model interpretability. Although some models may give slightly better predictive accuracy, simpler models such as logistic regression and GLMs are often easier to explain in an actuarial or business context.
