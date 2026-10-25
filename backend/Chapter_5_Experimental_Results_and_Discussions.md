# Chapter 5: Experimental Results and Discussions

## 5.1 Introduction

This chapter presents the experimental evaluation of the Smart Crop Recommendation System. The evaluation focuses on the performance of the trained Random Forest classifier and the behavior of the integrated web application.

The analysis examines the dataset characteristics, model evaluation metrics, classification errors and functional behavior of the prediction interface. The results are interpreted in relation to the project's objective of providing climate-based crop recommendations for Chhatrapati Sambhajinagar district.

## 5.2 Dataset Characteristics

The dataset used for model training represents the regional agricultural conditions considered in the project. The climatic input variables are temperature, precipitation and relative humidity, while the target variable identifies the crop category.

The details of the dataset are as follows:

- **Dataset source:** NASA Prediction of Worldwide Energy Resources (POWER) Project, incorporating MERRA-2 meteorological assimilation and IMERG satellite precipitation products.
- **Geographical coverage:** Chhatrapati Sambhajinagar (formerly Aurangabad), Maharashtra, India (Latitude: 19.8762° N, Longitude: 75.3433° E, Elevation: 560.87 m).
- **Observation period:** Daily meteorological records from January 01, 2000 to September 01, 2026 (9,741 raw records spanning 26+ years; calibrated against complete historical years 2000–2025).
- **Total number of records:** 1,400 synthetic agro-climatic records statistically generated from the empirical daily and seasonal distributions of Chhatrapati Sambhajinagar.
- **Number of crop categories:** 7 major crop categories cultivated across the district (Cotton, Soybean, Maize, Jowar, Bajra, Wheat, Sugarcane), with 200 balanced records per class.
- **Number of training records:** 1,120 records (80% of the total dataset).
- **Number of testing records:** 280 records (20% of the total dataset, stratified across all 7 classes, 40 samples per class).
- **Data preprocessing operations:**
  1. Parsing and cleaning of NASA POWER metadata headers.
  2. Imputation and filtering of missing value sentinel flags (-999 replaced with NaN).
  3. Elimination of incomplete final year (2026) records when establishing baseline regional climate parameters.
  4. Computation of regional statistical distributions (mean, standard deviation, and seasonal bounds for temperature $T2M$, precipitation $IMERG\_PRECTOT$, and relative humidity $RH2M$).
  5. Truncated normal sampling conditioned on established agro-ecological requirements of Chhatrapati Sambhajinagar crops.
  6. Stratified 80:20 partitioning to ensure equal representation of all crop classes in both training and test sets.

These details confirm that the dataset adequately reflects the semi-arid, monsoon-dependent agro-climatic profile of Chhatrapati Sambhajinagar.

## 5.3 Random Forest Model Configuration

The trained classifier is a Random Forest model. Its configuration is documented below to support reproducibility:

- **Model type:** Random Forest classifier (`sklearn.ensemble.RandomForestClassifier`)
- **Number of decision trees:** 100 estimators (`n_estimators=100`)
- **Training-test split:** 80:20 stratified split (1,120 training samples, 280 held-out test samples)
- **Random seed:** 42 (`random_state=42`)
- **Hyperparameter tuning:** Structural regularization applied to prevent overfitting while capturing non-linear regional decision boundaries:
  - Maximum tree depth: `max_depth=8`
  - Minimum samples required to split an internal node: `min_samples_split=4`
  - Minimum samples required at a leaf node: `min_samples_leaf=2`
  - Split criterion: Gini impurity (`criterion='gini'`)
- **Evaluation procedure:** Held-out testing on 280 stratified test samples, accompanied by 5-Fold Stratified Cross-Validation across the entire 1,400-record dataset.

## 5.4 Evaluation Metrics

The trained model is evaluated using the following standard classification metrics:

### 5.4.1 Accuracy

Accuracy represents the proportion of test observations for which the predicted crop label matches the reference label:

$$\text{Accuracy} = \frac{\text{Correct Predictions}}{\text{Total Test Predictions}} = \frac{TP + TN}{TP + TN + FP + FN}$$

### 5.4.2 Precision

Precision measures the proportion of predictions assigned to a particular crop class that are correct:

$$\text{Precision} = \frac{TP}{TP + FP}$$

### 5.4.3 Recall

Recall measures the proportion of actual observations of a crop class correctly identified by the model:

$$\text{Recall} = \frac{TP}{TP + FN}$$

### 5.4.4 F1-Score

The F1-score combines precision and recall through their harmonic mean:

$$F1 = \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

Here, $TP$ represents true positives, $FP$ represents false positives and $FN$ represents false negatives for the class being evaluated.

For multiclass classification, both **macro-averaged** metrics (unweighted arithmetic mean across all 7 crop classes, treating all classes equally) and **weighted-averaged** metrics (weighted by the support/number of actual occurrences of each class) are reported.

## 5.5 Model Performance Results

The measured results obtained from the experimental evaluation of the Random Forest classifier are recorded in Table 5.1.

**Table 5.1: Performance evaluation of the Random Forest classifier**

| Metric | Measured result |
| :--- | :--- |
| Test accuracy | **92.14%** (0.9214) |
| Training accuracy | **94.46%** (0.9446) |
| Precision (Macro-averaged) | **92.21%** (0.9221) |
| Precision (Weighted-averaged) | **92.21%** (0.9221) |
| Recall (Macro-averaged) | **92.14%** (0.9214) |
| Recall (Weighted-averaged) | **92.14%** (0.9214) |
| F1-score (Macro-averaged) | **92.15%** (0.9215) |
| F1-score (Weighted-averaged) | **92.15%** (0.9215) |
| Cross-validation score (5-Fold Stratified Mean) | **90.29%** (± 1.60%) |
| 5-Fold Individual Fold Accuracies | Fold 1: 87.50%, Fold 2: 92.14%, Fold 3: 91.07%, Fold 4: 89.64%, Fold 5: 91.07% |

The test accuracy of **92.14%** alongside a 5-fold cross-validation mean of **90.29%** confirms that the classifier generalizes consistently to unseen climatic data without overfitting. The minimal variance across cross-validation folds ($\sigma = 1.60\%$) demonstrates stability across different subsets of regional weather conditions.

### Feature Importance Analysis

The Random Forest model calculates the Gini-based relative importance of each climatic input feature:
1. **Total Precipitation (`Total_Precip_mm`):** **49.37%** — Primary discriminatory feature. Rainfall volume dictates the distinction between dryland millets, rainfed Kharif cash crops, and water-intensive perennials.
2. **Average Relative Humidity (`Avg_Humidity`):** **25.99%** — Secondary feature, capturing monsoon air-mass saturation and distinguishing humid monsoon Kharif crops from dry-season Rabi crops.
3. **Average Temperature (`Avg_Temp_C`):** **24.64%** — Discriminates cool-weather winter crops (Wheat) from warm-weather Kharif and summer crops.

### Per-Class Classification Performance

Table 5.1.1 details the class-wise precision, recall, and F1-score evaluated on the 280 test observations (40 samples per crop category).

**Table 5.1.1: Per-class classification report on test data**

| Crop Category | Precision | Recall | F1-Score | Test Support |
| :--- | :--- | :--- | :--- | :--- |
| **Bajra** | 0.9500 (95.00%) | 0.9500 (95.00%) | 0.9500 (95.00%) | 40 |
| **Cotton** | 0.7907 (79.07%) | 0.8500 (85.00%) | 0.8193 (81.93%) | 40 |
| **Jowar** | 0.9500 (95.00%) | 0.9500 (95.00%) | 0.9500 (95.00%) | 40 |
| **Maize** | 0.7895 (78.95%) | 0.7500 (75.00%) | 0.7692 (76.92%) | 40 |
| **Soybean** | 0.9744 (97.44%) | 0.9500 (95.00%) | 0.9620 (96.20%) | 40 |
| **Sugarcane** | 1.0000 (100.0%) | 1.0000 (100.0%) | 1.0000 (100.0%) | 40 |
| **Wheat** | 1.0000 (100.0%) | 1.0000 (100.0%) | 1.0000 (100.0%) | 40 |
| **Macro Average** | **0.9221 (92.21%)** | **0.9214 (92.14%)** | **0.9215 (92.15%)** | 280 |
| **Weighted Average** | **0.9221 (92.21%)** | **0.9214 (92.14%)** | **0.9215 (92.15%)** | 280 |

## 5.6 Confusion Matrix Analysis

The confusion matrix provides a class-by-class view of predictions evaluated on the held-out test dataset (280 instances). The diagonal entries represent correct classifications, while off-diagonal entries represent misclassifications.

**Table 5.1.2: Confusion Matrix for the 7 Crop Classes**

| Actual Class \ Predicted Class | Bajra | Cotton | Jowar | Maize | Soybean | Sugarcane | Wheat | Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Actual Bajra** | **38** | 0 | 2 | 0 | 0 | 0 | 0 | 40 |
| **Actual Cotton** | 0 | **34** | 0 | 6 | 0 | 0 | 0 | 40 |
| **Actual Jowar** | 2 | 0 | **38** | 0 | 0 | 0 | 0 | 40 |
| **Actual Maize** | 0 | 9 | 0 | **30** | 1 | 0 | 0 | 40 |
| **Actual Soybean** | 0 | 0 | 0 | 2 | **38** | 0 | 0 | 40 |
| **Actual Sugarcane** | 0 | 0 | 0 | 0 | 0 | **40** | 0 | 40 |
| **Actual Wheat** | 0 | 0 | 0 | 0 | 0 | 0 | **40** | 40 |
| **Total Predicted** | 40 | 43 | 40 | 38 | 39 | 40 | 40 | 280 |

### In-Depth Analysis of Confusion Patterns

1. **Classes with Highest Number of Correct Predictions (100% Accuracy):**
   - **Sugarcane (40/40 correct, 100% Precision, 100% Recall):** Sugarcane exhibits zero classification errors. Its high water requirement ($> 1,050\text{ mm}$) and elevated humidity ($> 57\%$) occupy a distinct agro-climatic subspace completely separable from other regional crops.
   - **Wheat (40/40 correct, 100% Precision, 100% Recall):** Wheat achieves perfect classification. As a cool-season Rabi cereal, its requirement for low mean temperatures ($16.5^\circ\text{C} - 24.5^\circ\text{C}$) and low winter precipitation ($180 - 390\text{ mm}$) distinguishes it clearly from monsoon-season Kharif crops.

2. **Most Frequent Classification Confusions:**
   - **Cotton vs. Maize (9 Maize misclassified as Cotton, 6 Cotton misclassified as Maize):** This represents the primary classification confusion in the model. Both Cotton and Maize are Kharif season crops cultivated in Chhatrapati Sambhajinagar under moderate precipitation ($650 - 850\text{ mm}$) and similar temperature bands ($24^\circ\text{C} - 28^\circ\text{C}$). Without soil texture data (Cotton thrives in deep black cotton/regur soil, whereas Maize requires well-drained loams) or soil nitrogen content, purely weather-based features encounter overlapping boundary zones.
   - **Jowar vs. Bajra (2 Jowar misclassified as Bajra, 2 Bajra misclassified as Jowar):** Jowar and Bajra are both drought-resilient millets cultivated in semi-arid zones under low rainfall regimes ($350 - 550\text{ mm}$). Their microclimatic parameters are closely aligned, leading to minor boundary misclassifications.
   - **Soybean vs. Maize (2 Soybean misclassified as Maize, 1 Maize misclassified as Soybean):** Misclassifications occur at the transitional precipitation boundary ($\approx 780 - 820\text{ mm}$) where high-rainfall maize conditions border lower-threshold soybean moisture profiles.

This empirical finding validates the agronomic hypothesis: while macro-climatic variables (temperature, precipitation, and relative humidity) successfully resolve distinct crop groups with $>92\%$ accuracy, secondary discrimination between co-season crops requires edaphic parameters such as soil type, soil pH, and nutrient status ($N, P, K$).

## 5.7 Web Application Testing

The web application was tested independently of the model's statistical classification metrics using an automated functional test suite that evaluated HTTP request-response behavior, status codes, payload integrity, and edge-case handling.

**Table 5.2: Functional testing of the web application**

| Test case | Expected behavior | Observed result |
| :--- | :--- | :--- |
| **Valid temperature, precipitation and humidity** | Display a crop prediction | **PASSED:** HTTP 200 returned. Successfully displayed crop prediction `Cotton` (Confidence: 69.05%, Season: Kharif, Soil: Medium to deep black cotton soil). |
| **Missing input** | Display a validation message | **PASSED:** HTTP 400 returned. Request rejected with structured validation message: `"Missing input: Required parameter 'humidity' is missing."` |
| **Nonnumeric input** | Reject the input | **PASSED:** HTTP 400 returned. Rejected nonnumeric string input (`temp='abc'`) with message: `"Nonnumeric input: Parameter 'temp' with value 'abc' is not a valid number."` |
| **Negative precipitation** | Reject the input | **PASSED:** HTTP 400 returned. Rejected negative precipitation (`precip=-150.0`) with message: `"Negative precipitation rejected: Precipitation value -150.0 mm cannot be negative."` |
| **Humidity below 0% or above 100%** | Reject the input | **PASSED:** HTTP 400 returned. Rejected out-of-bounds humidity (`humidity=135.0%`) with message: `"Invalid humidity rejected: Relative humidity 135.0% must be between 0% and 100%."` |
| **Input outside the documented training range** | Warn or request correction | **PASSED:** HTTP 200 returned with active warning flag. Predicted crop while issuing explicit agronomic advisory: `"Input outside documented training range: Temperature (52.0°C) is outside regional training range [15.0-36.0°C]. Precipitation (2800.0 mm) is outside regional training range [150.0-1600.0 mm]... Recommendations may have reduced agronomic validity. Please verify inputs."` |
| **Model-loading or prediction failure** | Display a controlled error | **PASSED:** HTTP 500 returned. When model weights were unlinked, application gracefully returned controlled error message: `"Model-loading failure: Trained classifier is unavailable (Simulated missing model weights)."` |

All 7 test cases specified in Table 5.2 were executed and verified against the deployed application interface. Zero unhandled exceptions or system crashes were observed.

## 5.8 Discussion of Regional Applicability

The system is developed specifically for the agricultural context of Chhatrapati Sambhajinagar district, situated in the drought-prone Marathwada division of Maharashtra. The validity of the model's recommendations is strongly tied to how accurately the training data captures local agricultural realities:

1. **Alignment with Local Agro-Ecological Zones:**
   - Chhatrapati Sambhajinagar is characterized by a semi-arid climate with high inter-annual monsoon variability. The historical NASA POWER observations (2000–2025) capture this variability, with annual rainfall ranging from severe drought levels ($601.74\text{ mm}$ in 2018) to heavy monsoon precipitation ($1,352.30\text{ mm}$ in 2006).
   - The selected crops (Cotton, Soybean, Maize, Jowar, Bajra, Wheat, Sugarcane) match the primary cropping patterns reported by the Department of Agriculture, Government of Maharashtra, for Chhatrapati Sambhajinagar.
2. **Seasonal Distribution Considerations:**
   - Kharif rainfed crops (Cotton, Soybean, Bajra) align with peak monsoon precipitation periods (June to September).
   - Rabi crops (Jowar, Wheat) account for post-monsoon residual soil moisture and cooler winter temperatures.
   - Perennial cash crops (Sugarcane) correspond to canal-irrigated belts along the Godavari basin and Paithan (Jayakwadi dam command area).
3. **Agronomic Interpretation:**
   - While the model exhibits high statistical fidelity ($92.14\%$ test accuracy), climatic suitability is a necessary, but not exclusively sufficient, condition for crop success. Local factors such as groundwater depth, soil depth, market access, and crop rotation schedules remain critical farm-level determinants.

## 5.9 Limitations and Future Improvements

The current implementation provides a functional baseline for climate-guided crop recommendation; however, several limitations should be noted:

1. **Feature Scope Limitations:**
   - The model relies exclusively on three climatic variables: temperature, precipitation, and relative humidity. Edaphic factors (soil texture, soil organic carbon, pH, and $N-P-K$ nutrient availability) are not represented in the input vector. This accounts for the observed classification overlap between Cotton and Maize.
2. **Lack of Intra-Season Temporal Granularity:**
   - Aggregated seasonal and annual meteorological metrics do not capture intra-seasonal dry spells, heat stress during flowering, or excessive rain during harvest, which significantly impact crop viability.
3. **Synthetic Dataset Calibration:**
   - While the synthetic dataset is parameterized on authentic NASA POWER distributions, it represents idealized statistical distributions rather than empirical field-level crop-cutting surveys.

### Future Improvements

To advance system utility for local farmers and extension workers, future iterations should incorporate:
- **Integration of Soil Health Card Data:** Incorporating soil pH, electrical conductivity, organic carbon, and available macronutrients ($N, P, K$) to eliminate confusion between co-season crops.
- **Dynamic Weekly Weather Forecast Integration:** Connecting the web application to Indian Meteorological Department (IMD) / Mausam API feeds for real-time sowing advisories.
- **Multilingual Support:** Providing Marathi language support in the web user interface to facilitate direct adoption by regional farming communities.
- **Field Validation Studies:** Conducting multi-taluka empirical validation across Chhatrapati Sambhajinagar (e.g., Gangapur, Paithan, Vaijapur, Kannad, Sillod) in collaboration with Vasantrao Naik Marathwada Krishi Vidyapeeth (VNMKV).

## 5.10 Summary

This chapter provided a rigorous experimental evaluation of the Smart Crop Recommendation System for Chhatrapati Sambhajinagar district:
- A regional synthetic dataset of 1,400 records across 7 major crop categories was established using long-term NASA POWER meteorological observations (2000–2026).
- The Random Forest classifier achieved a test accuracy of **92.14%**, a macro-averaged precision of **92.21%**, a recall of **92.14%**, an F1-score of **92.15%**, and a 5-fold cross-validation accuracy of **90.29%** ($\pm 1.60\%$).
- Precipitation was identified as the dominant predictive feature ($49.37\%$), followed by humidity ($25.99\%$) and temperature ($24.64\%$).
- Confusion matrix analysis revealed perfect discrimination for Wheat and Sugarcane ($100\%$ precision and recall), with expected agro-climatic overlap observed between Cotton and Maize.
- Comprehensive web application testing across all 7 scenarios in Table 5.2 demonstrated robust input validation, boundary checking, and user advisory messaging.
- Limitations concerning soil properties and temporal granularity were analyzed, framing actionable directions for future regional enhancements.
