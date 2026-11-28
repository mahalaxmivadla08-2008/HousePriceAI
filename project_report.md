# HousePriceAI – Real Estate House Price Prediction Using Machine Learning

## 1. Project Overview

HousePriceAI is a machine learning-based application developed to predict residential property prices using housing-related features.

The project uses historical housing data to train and evaluate multiple regression algorithms. Based on the evaluation results, the best-performing model is integrated into an interactive Streamlit dashboard where users can enter property details and obtain an estimated house price.

The project was developed as part of the Bleep Education internship under project ML-06.

### Project Details

| Item | Description |
|---|---|
| Project Name | HousePriceAI |
| Project ID | ML-06 |
| Domain | Machine Learning |
| Project Type | Regression |
| Dataset | Ames Housing Dataset |
| Programming Language | Python |
| Best Model | Gradient Boosting Regressor |
| Interface | Streamlit Web Application |

## 2. Problem Statement

Estimating the market value of a residential property can be challenging because house prices depend on several factors, including property size, construction quality, location-related characteristics, number of rooms, bathrooms, and garage facilities.

Traditional price estimation methods may involve manual calculations and subjective judgments.

The objective of this project is to develop a machine learning system that learns patterns from historical housing data and predicts house prices based on the characteristics of a property.

## 3. Project Objectives

The major objectives are:

1. Understand and analyze a real-world housing dataset.
2. Perform data cleaning and preprocessing.
3. Identify important features affecting house prices.
4. Apply multiple regression algorithms.
5. Compare model performance using evaluation metrics.
6. Select the best-performing regression model.
7. Save the trained model for reuse.
8. Develop an interactive house price prediction dashboard.
9. Evaluate predictions using actual and predicted values.

## 4. Dataset Description

The project uses the Ames Housing Dataset, obtained through the OpenML dataset interface using Scikit-learn's `fetch_openml()` function.

The dataset contains information about residential properties in Ames, Iowa.

### Dataset Characteristics

| Property | Details |
|---|---|
| Dataset Name | Ames Housing / House Prices |
| Original Records | 1,460 |
| Original Features | 81 columns |
| Target Variable | SalePrice |
| Problem Type | Supervised Regression |
| Data Types | Numerical and categorical |

The target variable, `SalePrice`, represents the actual sale price of a residential property.

The dataset contains information about:
- Property size and area
- Overall construction quality
- Number of bedrooms and bathrooms
- Basement characteristics
- Garage facilities
- Construction and renovation years
- Kitchen and other property features

The dataset was downloaded and loaded into a Pandas DataFrame for analysis.

## 5. Tools and Technologies

The following technologies were used:

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning and preprocessing |
| Joblib | Saving and loading the trained model |
| Streamlit | Interactive dashboard |
| Google Colab | Model development and execution |
| GitHub | Project version control and hosting |
| Streamlit Community Cloud | Dashboard deployment |

## 6. Exploratory Data Analysis

Exploratory Data Analysis (EDA) was performed to understand the structure, distribution, and relationships within the dataset.

The following analyses were conducted:

### 6.1 Dataset Inspection

The dataset dimensions, column information, data types, and statistical summaries were examined.

This helped identify numerical and categorical variables and understand their distributions.

### 6.2 Missing Value Analysis

Missing values were examined across the dataset.

Numerical missing values were handled using median imputation, while missing categorical values were replaced with the label `Missing` during the initial data-cleaning process.

The model preprocessing pipeline also applies suitable imputers to training data.

### 6.3 Sale Price Distribution

A histogram was created to understand the distribution of the target variable, `SalePrice`.

This analysis helped examine how property prices are distributed across the dataset.

### 6.4 Overall Quality and Sale Price

A box plot was created to study the relationship between overall property quality and sale price.

This analysis helped examine how construction and material quality relate to property value.

### 6.5 Living Area and Sale Price

A scatter plot was used to examine the relationship between above-ground living area (`GrLivArea`) and sale price.

This helped visualize how living space relates to the price of residential properties.

## 7. Data Preprocessing and Feature Engineering

Data preprocessing was performed to prepare the dataset for machine learning.

### 7.1 Removing Unnecessary Columns

The `Id` column was removed because it is an identifier rather than a meaningful property characteristic for price prediction.

### 7.2 Handling Missing Values

Missing numerical values were filled using median values.

Missing categorical values were initially filled with the label `Missing`.

The training pipeline also includes numerical and categorical imputation.

### 7.3 Feature Engineering

Four additional features were created to represent useful combinations of existing variables.

**HouseAge**

Calculates the age of the house at the time of sale.

`HouseAge = YrSold - YearBuilt`

**RemodAge**

Calculates the number of years since the last remodeling.

`RemodAge = YrSold - YearRemodAdd`

**TotalSF**

Calculates the combined basement and floor area.

`TotalSF = TotalBsmtSF + 1stFlrSF + 2ndFlrSF`

**TotalBathrooms**

Combines full and half bathrooms using half-bath equivalents.

`TotalBathrooms = FullBath + 0.5 × HalfBath + BsmtFullBath + 0.5 × BsmtHalfBath`

These engineered features were included to provide additional information to the prediction models.

### 7.4 Separating Features and Target

The dataset was divided into:

- X: Independent variables containing property characteristics.
- y: Target variable containing the actual sale prices.

The target column `SalePrice` was excluded from the input features.

### 7.5 Train-Test Split

The dataset was divided into training and testing subsets.

| Parameter | Value |
|---|---|
| Training Percentage | 80% |
| Testing Percentage | 20% |
| Random State | 42 |
| Training Records | 1,168 |
| Testing Records | 292 |

The training dataset was used to fit the models, while the testing dataset was used to evaluate their performance.

## 8. Machine Learning Algorithms

Four regression algorithms were implemented and compared.

### 8.1 Linear Regression

Linear Regression is a supervised learning algorithm that models the relationship between input variables and a continuous target variable.

It was used as a baseline model for house price prediction.

### 8.2 Decision Tree Regressor

Decision Tree Regression uses decision rules to divide data into smaller groups and predict numerical values.

It can model nonlinear relationships between property characteristics and prices.

### 8.3 Random Forest Regressor

Random Forest is an ensemble learning algorithm that combines multiple decision trees to improve prediction performance and reduce the limitations of an individual decision tree.

### 8.4 Gradient Boosting Regressor

Gradient Boosting is an ensemble technique that builds models sequentially. Each new model attempts to improve upon the errors made by the previous models.

It achieved the best performance among the four algorithms evaluated in this project.

## 9. Model Evaluation

The trained models were evaluated using three regression metrics.

### 9.1 Mean Absolute Error (MAE)

MAE measures the average absolute difference between actual and predicted house prices.

A lower MAE indicates better prediction accuracy.

### 9.2 Root Mean Squared Error (RMSE)

RMSE measures the square root of the average squared prediction errors.

It gives greater weight to larger prediction errors.

A lower RMSE indicates better model performance.

### 9.3 R-Squared Score (R²)

R² measures how well the model explains variation in the target variable.

A score closer to 1 indicates a better fit on the evaluated dataset.

### 9.4 Model Comparison Results

The following results were obtained from the testing dataset.

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Gradient Boosting | 16,167.92 | 26,861.02 | 0.905934 |
| Random Forest | 17,928.78 | 30,066.14 | 0.882147 |
| Linear Regression | 20,725.76 | 31,360.48 | 0.871781 |
| Decision Tree | 26,764.00 | 41,616.87 | 0.774199 |

### 9.5 Best Model Selection

Gradient Boosting Regressor was selected as the final model because it achieved:

- Lowest MAE: 16,167.92
- Lowest RMSE: 26,861.02
- Highest R² Score: 0.905934

The R² score indicates that the model explains approximately 90.59% of the variation in sale prices in the test dataset.

These results show that Gradient Boosting performed better than the other evaluated algorithms on the selected test split.

## 10. Feature Importance Analysis

Permutation importance was used to examine the influence of input features on model prediction performance.

The method measures the increase in prediction error when the values of a feature are randomly shuffled.

The following are the top ten features from the analysis.

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | TotalSF | 2.380253 × 10⁹ |
| 2 | OverallQual | 1.114552 × 10⁹ |
| 3 | 2ndFlrSF | 2.667674 × 10⁸ |
| 4 | TotalBathrooms | 1.380963 × 10⁸ |
| 5 | GarageCars | 1.335686 × 10⁸ |
| 6 | GrLivArea | 1.020103 × 10⁸ |
| 7 | BsmtQual | 8.558770 × 10⁷ |
| 8 | OverallCond | 7.160640 × 10⁷ |
| 9 | KitchenQual | 6.208611 × 10⁷ |
| 10 | LotArea | 5.666052 × 10⁷ |

### Observations

The analysis identified `TotalSF` as the most influential feature, followed by `OverallQual`.

Other important features included second-floor area, total bathrooms, garage capacity, and living area.

This indicates that property size, construction quality, and facilities contributed substantially to prediction performance in the evaluated model.

Permutation importance values are error-increase measurements, not percentages.

## 11. Actual vs Predicted Price Analysis

The trained Gradient Boosting model was used to generate predictions for the test dataset.

Actual prices were compared with predicted prices to understand the model's performance on individual properties.

The following are ten sample predictions obtained during evaluation.

| Actual Price | Predicted Price |
|---:|---:|
| 154,500 | 143,712.49 |
| 325,000 | 348,773.12 |
| 115,000 | 113,316.15 |
| 159,000 | 151,251.43 |
| 315,500 | 332,621.59 |
| 75,500 | 81,237.35 |
| 311,500 | 211,653.08 |
| 146,000 | 150,521.58 |
| 84,500 | 81,237.35 |
| 135,500 | 143,137.70 |

### Error Analysis

The comparison showed that predictions were reasonably close to actual prices for several test samples.

However, some properties had larger prediction errors.

For example, one property had an actual price of 311,500, while the predicted price was 211,653.08.

This demonstrates that prediction accuracy can vary depending on individual property characteristics.

The model should therefore be treated as an estimation tool rather than a guarantee of the final market price.

## 12. Model Saving and Reusability

After selecting the best-performing model, it was saved using Joblib.

The saved file is:

`house_price_model.pkl`

The model was downloaded from Google Colab and included in the GitHub project repository.

Saving the trained pipeline allows the application to load and reuse the model without repeating the complete training process every time a user requests a prediction.

The cleaned dataset was also exported as:

`ames_housing_cleaned.csv`

## 13. Streamlit Dashboard Development

An interactive web application was developed using Streamlit.

The dashboard allows users to enter property details and obtain an estimated house price.

### 13.1 User Input Features

The dashboard includes the following inputs:

- Living area
- Lot area
- Overall quality
- Number of bedrooms
- Number of bathrooms
- Year built
- Garage capacity
- Basement area
- Year of sale

### 13.2 Prediction Process

The application loads the saved machine learning model and cleaned dataset.

When a user enters property details and selects the prediction button, the application prepares the input data and passes it to the trained model.

The model generates an estimated sale price, which is displayed on the dashboard.

### 13.3 Deployment

The project source code and supporting files were uploaded to GitHub.

The Streamlit application was deployed using Streamlit Community Cloud and successfully opened in a web browser.

A sample dashboard prediction produced the following result:

**Estimated House Price: $136,857.09**

This confirms that the deployed dashboard successfully loaded the saved model and generated a prediction for the entered sample property details.

## 14. Project Results

The project successfully completed the main machine learning workflow.

The key outcomes are:

1. Loaded and analyzed the Ames Housing Dataset containing 1,460 records.
2. Performed data cleaning and feature engineering.
3. Implemented four regression algorithms.
4. Compared models using MAE, RMSE, and R².
5. Selected Gradient Boosting Regressor as the best-performing model.
6. Obtained an R² score of 0.905934 on the test dataset.
7. Performed permutation-based feature importance analysis.
8. Compared actual and predicted prices.
9. Saved the trained model using Joblib.
10. Developed and deployed an interactive Streamlit dashboard.

## 15. Limitations

Although the model achieved good evaluation results, the project has certain limitations.

- The model was trained using the Ames, Iowa housing dataset.
- Its predictions reflect patterns in that dataset and may not generalize to other cities or countries.
- The model depends on the quality and representativeness of the training data.
- Some individual predictions may have relatively large errors.
- The dashboard provides estimated prices, not official property valuations.
- The model has not been validated against current real estate market transactions.

## 16. Future Enhancements

The project can be improved in the future by:

1. Incorporating more recent housing transaction datasets.
2. Adding location-specific property information.
3. Evaluating additional regression algorithms.
4. Performing hyperparameter optimization.
5. Improving dashboard input validation.
6. Monitoring prediction errors using new data.
7. Improving model generalization through additional datasets.

## 17. Conclusion

HousePriceAI demonstrates how machine learning can be applied to residential property price estimation.

The project covered the complete workflow, including dataset collection, exploratory data analysis, preprocessing, feature engineering, model training, evaluation, model saving, and web application deployment.

Four regression algorithms were compared, and Gradient Boosting Regressor achieved the best performance, with an MAE of 16,167.92, an RMSE of 26,861.02, and an R² score of 0.905934.

The trained model was integrated into a Streamlit dashboard, allowing users to enter property characteristics and receive estimated house prices.

Overall, the project provided practical experience in data analysis, supervised machine learning, model evaluation, and application deployment.

## 18. References

1. Ames Housing Dataset – OpenML: https://www.openml.org/
2. Scikit-learn Documentation: https://scikit-learn.org/
3. Pandas Documentation: https://pandas.pydata.org/docs/
4. NumPy Documentation: https://numpy.org/doc/
5. Streamlit Documentation: https://docs.streamlit.io/
6. Joblib Documentation: https://joblib.readthedocs.io/
7. Matplotlib Documentation: https://matplotlib.org/
8. Seaborn Documentation: https://seaborn.pydata.org/
