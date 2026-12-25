# Heavy Equipment Selling Price Prediction

Kaggle competetion for the **IIT Madras Diploma in Data Science**, predicting equipment selling prices (`TargetValue`) from **138,701 training records** and generating predictions for **15,000 test records**. Evaluation metric: **RMSLE**. Modified version of original: https://www.kaggle.com/competitions/heavy-equipment-selling-price-prediction-challenge/overview

<img width="1254" height="958" alt="image" src="https://github.com/user-attachments/assets/3ca3b7d5-fabf-45ac-bf7e-2772be491fc9" />
Leaderboard: 2.2% :( would have been 1% is only kaggle accepted the already running notebook before due date :sobs: 
<img width="1201" height="90" alt="image" src="https://github.com/user-attachments/assets/340ad374-c501-42bc-bf9f-8e5a6910e280" />




## Technical Progression

1. **Initial baseline - `main.ipynb`, v1–3:** Built a scikit-learn pipeline with median/mode imputation, ordinal categorical encoding, and `HistGradientBoostingRegressor`.

2. **LightGBM + feature engineering - v4–12:** Switched to native categorical boosting and `log1p` target training to align with RMSLE. Added transaction-date features, cleaned manufacture years, derived equipment age and usage features, and introduced frequency encoding and five-fold out-of-fold target encoding.

3. **EDA + model comparisons - v13–28:** Analyzed price skew, missingness, time trends, and equipment categories. Compared Ridge, Random Forest, and LightGBM; expanded interaction features and tested random versus price-stratified validation.

4. **Tuning + encoding refinements - v29–60:** Iterated on learning rate, tree capacity, regularization, and early stopping. Explored three-seed ensembles and ten-fold CV; added smoothed product/date-group target encodings, age bins, and descriptor-derived features.

5. **Final LightGBM ensemble - v61–64:** Combined base and expanded-feature models with product/date-group price lookups in log space. Reduced the final training setup to **four folds × two models** to balance runtime and accuracy.

6. **GPU CatBoost - `catboost.ipynb`, v1–8:** Explored native categorical interactions without manual target encoding. Expanded to **108 features**, including parsed capacity ranges and specification-completeness signals; used GPU training, early stopping, and five-fold log-space prediction averaging.

