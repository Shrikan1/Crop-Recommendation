"""
Script to train, evaluate and save a Random Forest Classifier
for Crop Recommendation in Chhatrapati Sambhajinagar, Maharashtra.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

def train_and_evaluate(dataset_path, model_output_path, random_seed=42):
    # 1. Load dataset
    df = pd.read_csv(dataset_path)
    print(f"Loaded dataset: {len(df)} records across {df['Recommended_Crop'].nunique()} crop categories.")
    
    feature_cols = ['Avg_Temp_C', 'Total_Precip_mm', 'Avg_Humidity']
    X = df[feature_cols]
    y = df['Recommended_Crop']
    
    # 2. Stratified Train-Test Split (80:20 ratio)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_seed, stratify=y
    )
    
    print(f"Training set: {len(X_train)} records (80%)")
    print(f"Testing set: {len(X_test)} records (20%)")
    
    # 3. Random Forest Model Configuration
    # n_estimators=100, max_depth=8 to balance model capacity and generalization
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=random_seed
    )
    
    # 4. Train Model
    rf.fit(X_train, y_train)
    
    # 5. Predictions
    y_train_pred = rf.predict(X_train)
    y_test_pred = rf.predict(X_test)
    
    # 6. Evaluation Metrics
    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    
    prec_macro = precision_score(y_test, y_test_pred, average='macro')
    prec_weighted = precision_score(y_test, y_test_pred, average='weighted')
    
    rec_macro = recall_score(y_test, y_test_pred, average='macro')
    rec_weighted = recall_score(y_test, y_test_pred, average='weighted')
    
    f1_macro = f1_score(y_test, y_test_pred, average='macro')
    f1_weighted = f1_score(y_test, y_test_pred, average='weighted')
    
    # 5-Fold Stratified Cross-Validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_seed)
    cv_scores = cross_val_score(rf, X, y, cv=skf, scoring='accuracy')
    
    print("\n" + "="*50)
    print("EXPERIMENTAL EVALUATION RESULTS (TABLE 5.1)")
    print("="*50)
    print(f"Training Accuracy:           {train_acc * 100:.2f}%")
    print(f"Test Accuracy:               {test_acc * 100:.2f}% ({test_acc:.4f})")
    print(f"Precision (Macro):           {prec_macro * 100:.2f}% ({prec_macro:.4f})")
    print(f"Precision (Weighted):        {prec_weighted * 100:.2f}% ({prec_weighted:.4f})")
    print(f"Recall (Macro):              {rec_macro * 100:.2f}% ({rec_macro:.4f})")
    print(f"Recall (Weighted):           {rec_weighted * 100:.2f}% ({rec_weighted:.4f})")
    print(f"F1-Score (Macro):            {f1_macro * 100:.2f}% ({f1_macro:.4f})")
    print(f"F1-Score (Weighted):         {f1_weighted * 100:.2f}% ({f1_weighted:.4f})")
    print(f"5-Fold CV Mean Accuracy:     {np.mean(cv_scores) * 100:.2f}% (std: {np.std(cv_scores) * 100:.2f}%)")
    print(f"5-Fold Individual Scores:    {[round(s, 4) for s in cv_scores]}")
    
    # 7. Classification Report
    labels = sorted(y.unique())
    print("\n" + "="*50)
    print("DETAILED CLASSIFICATION REPORT")
    print("="*50)
    report = classification_report(y_test, y_test_pred, target_names=labels, digits=4)
    print(report)
    
    # 8. Confusion Matrix
    cm = confusion_matrix(y_test, y_test_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=[f"Actual_{l}" for l in labels], columns=[f"Pred_{l}" for l in labels])
    print("\n" + "="*50)
    print("CONFUSION MATRIX")
    print("="*50)
    print(cm_df)
    
    # Feature Importance
    print("\n" + "="*50)
    print("FEATURE IMPORTANCES")
    print("="*50)
    for feat, imp in zip(feature_cols, rf.feature_importances_):
        print(f"  {feat}: {imp:.4f} ({imp*100:.2f}%)")
        
    # 9. Save model
    joblib.dump(rf, model_output_path)
    print(f"\nTrained model successfully serialized and saved to: {model_output_path}")
    
    return {
        'train_acc': train_acc,
        'test_acc': test_acc,
        'prec_macro': prec_macro,
        'prec_weighted': prec_weighted,
        'rec_macro': rec_macro,
        'rec_weighted': rec_weighted,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'cv_mean': np.mean(cv_scores),
        'cv_std': np.std(cv_scores),
        'cv_scores': cv_scores,
        'labels': labels,
        'confusion_matrix': cm,
        'report': report
    }

if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, 'Crop_Recommendation_CSN.csv')
    model_path = os.path.join(base_dir, 'crop_rf_model.joblib')
    train_and_evaluate(data_path, model_path)
