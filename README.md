# Wine Quality Prediction using Machine Learning

## Project Overview

This project focuses on predicting wine quality using machine learning techniques. The dataset contains chemical properties of different wines, and the objective is to determine whether a wine is of good quality or not.
A new binary variable called “best quality” is created from the original quality score. Wines with a quality score greater than 5 are classified as high-quality, while others are classified as low-quality.
The project demonstrates a complete machine learning workflow including data preprocessing, feature engineering, normalization, model training, and evaluation.

## Dataset Information

The dataset contains chemical attributes of wine samples along with their quality rating.
Some important features include:

## Feature	Description
* fixed acidity	Level of non-volatile acids
* volatile acidity	Amount of acetic acid
* citric acid	Citric acid content
* residual sugar	Remaining sugar after fermentation
* chlorides	Salt content
* free sulfur dioxide	Free SO₂ level
* total sulfur dioxide	Total SO₂ level
* density	Density of wine
* pH	Acidity level
* sulphates	Potassium sulphate content
* alcohol	Alcohol percentage
* quality	Quality rating (0–10)

The quality column is converted into a binary classification problem:

1 → Best Quality (quality > 5)
0 → Not Best Quality

## Project Workflow

* Data Loading

The dataset is loaded using Pandas.

df = pd.read_csv("winequalityN.csv")

Initial inspection is done using .head(), .info(), and .describe() to understand the dataset structure.

* Data Cleaning

Missing values are detected using:

df.isnull().sum()

Columns containing missing values are filled using the mean value of the respective column.

* Data Visualization

Histograms are generated to understand the distribution of different chemical properties.

Example:

df.hist(bins=20, figsize=(10,10))

Bar charts are also used to analyze the relationship between wine quality and alcohol content.

* Data Preprocessing
Handling Categorical Data

Wine type values are converted into numeric format:

White → 1

Red → 0

Feature Engineering

A new column called best quality is created.

df['best quality'] = [1 if x > 5 else 0 for x in df.quality]

This converts the problem into a binary classification task.

* Feature Selection

Input features and target variable are separated:

features = df.drop(['quality','best quality'],axis=1)
target = df['best quality']

* Train Test Split

The dataset is divided into training and testing data.

train_test_split(features,target,test_size=0.2)

Training data is used to train the models while testing data evaluates their performance.

* Feature Scaling

Feature normalization is performed using MinMaxScaler to scale all features between 0 and 1.

scaler = MinMaxScaler()
xtrain = scaler.fit_transform(xtrain)
xtest = scaler.transform(xtest)

Scaling improves model performance, especially for algorithms sensitive to feature magnitude.

### Model Training

Three machine learning algorithms are trained:

* Logistic Regression

* XGBoost Classifier

* Support Vector Classifier (SVC)

Each model learns patterns from the training dataset to predict wine quality.

* Model Evaluation

The models are evaluated using:

* ROC-AUC Score

* Confusion Matrix

* Classification Report

Example:

confusion_matrix(ytest, model.predict(xtest))

The confusion matrix helps visualize prediction performance.


## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-learn
* XGBoost

## Conclusion

This project demonstrates how machine learning models can be used to classify wine quality based on chemical characteristics. After preprocessing and normalization, multiple classification algorithms were trained and evaluated.

The results show how machine learning can effectively identify patterns in wine composition and predict wine quality.
