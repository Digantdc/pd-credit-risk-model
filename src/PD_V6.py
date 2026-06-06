import numpy as np
import pandas as pd
import datetime
import matplotlib.pyplot as plt
import shap
import xlsxwriter

# scikit-learn and imblearn imports for modeling and tuning
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import roc_curve, roc_auc_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import ADASYN
from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV

# --- Helper function for PSI computation ---
def compute_psi_details(expected, actual, numBins=10):
    """
    Computes PSI and returns:
      psi_value (as a fraction, e.g., 0.04 for 4%), expected_percents, actual_percents, and bin_labels.
    PSI is computed over 'numBins' bins.
    """
    breakpoints = np.linspace(0, 100, numBins + 1) / 100.0
    expected_percents = []
    actual_percents = []
    bin_labels = []
    
    for i in range(numBins):
        expected_count = np.sum((expected >= breakpoints[i]) & (expected < breakpoints[i+1]))
        actual_count = np.sum((actual >= breakpoints[i]) & (actual < breakpoints[i+1]))
        expected_pct = expected_count / len(expected)
        actual_pct = actual_count / len(actual)
        expected_percents.append(expected_pct)
        actual_percents.append(actual_pct)
        bin_labels.append(f"{breakpoints[i]:.1f}-{breakpoints[i+1]:.1f}")
    
    psi_value = 0
    for exp_pct, act_pct in zip(expected_percents, actual_percents):
        if exp_pct == 0:
            exp_pct = 0.0001
        if act_pct == 0:
            act_pct = 0.0001
        psi_value += (act_pct - exp_pct) * np.log(act_pct / exp_pct)
    
    # Return PSI as a fraction (e.g., 0.04 means 4%)
    return psi_value / 100.0, expected_percents, actual_percents, bin_labels

# --- PD, LGD, EAD, ECL Modeling, SHAP and Simulation Pipeline ---
def run_monte_carlo_pd(df, date_2026, date_2027, n_sims=1000):
    """
    Builds a PD model and computes PD estimates along with LGD, EAD and ECL:
      1) Converts 'Default_Status' into a binary flag 'Default_Flag' (assumes "Rejected" = default).
      2) Uses these features:
           Numeric: Loan_Amount, Interest_Rate, CIBIL_Score, Time_in_months, Age, Vintage,
                    ADB, Enquiries_L3M, Business_vintage, DPD_30, DPD_90, Risk_Bucket
           Categorical: Industry, State, Loan_Type
         (Risk_Bucket is now numeric.)
      3) Constructs a pipeline that one-hot encodes categorical features, oversamples using ADASYN,
         and fits an XGBoost classifier calibrated with Platt scaling.
      4) Tunes hyperparameters with RandomizedSearchCV.
      5) Predicts default probabilities (p_hat).
      6) Adjusts p_hat via macro factors (baseline for Jan 2026, stressed for Jan 2027).
      7) Runs a Monte Carlo simulation to compute PD for Jan 2026 and Jan 2027.
      8) Computes LGD (using Recovery_Rate if available, else assumes 0.6) and sets EAD = half of Loan_Amount.
      9) Computes ECL as: ECL = PD * LGD * EAD for both horizons.
     10) Sets TTC_PD = PD_Jan2027.
     11) Computes SHAP values for the underlying XGBoost model and saves a SHAP summary plot.
     12) Returns the DataFrame with added columns.
    """
    # (A) Create Default_Flag.
    if "Default_Status" not in df.columns:
        raise ValueError("Column 'Default_Status' is missing from the DataFrame!")
    df["Default_Flag"] = (df["Default_Status"] == "Rejected").astype(int)
    
    # (B) Feature Selection.
    expected_numeric = [
        "Loan_Amount", "Interest_Rate", "CIBIL_Score", "Time_in_months",
        "Age", "Vintage", "ADB", "Enquiries_L3M", "Business_vintage", "DPD_30", "DPD_90", "Risk_Bucket"
    ]
    expected_categorical = [
        "Industry", "State", "Loan_Type"
    ]
    for col in expected_numeric + expected_categorical:
        if col not in df.columns:
            raise ValueError(f"Column '{col}' is missing from the DataFrame!")
    
    numeric_features = expected_numeric
    categorical_features = expected_categorical
    feature_cols = numeric_features + categorical_features

    X = df[feature_cols].copy()
    y = df["Default_Flag"].copy()
    
    # (C) Build the Modeling Pipeline.
    numeric_transformer = "passthrough"
    categorical_transformer = OneHotEncoder(drop="first", sparse_output=False)
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )
    
    oversampler = ADASYN(random_state=42)
    
    base_clf = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    calibrated_clf = CalibratedClassifierCV(estimator=base_clf, cv=5, method="sigmoid")
    
    pipeline = ImbPipeline(steps=[
        ("prep", preprocessor),
        ("oversample", oversampler),
        ("clf", calibrated_clf)
    ])
    
    # (D) Hyperparameter Tuning.
    param_distributions = {
        "clf__estimator__n_estimators": [50, 100, 150, 200],
        "clf__estimator__max_depth": [3, 5, 7, 9],
        "clf__estimator__learning_rate": [0.01, 0.05, 0.1, 0.2],
        "clf__estimator__gamma": [0, 0.1, 0.5, 1],
        "clf__estimator__subsample": [0.7, 0.8, 0.9, 1.0]
    }
    
    random_search = RandomizedSearchCV(
        pipeline, param_distributions=param_distributions,
        n_iter=20, scoring="roc_auc", cv=5, random_state=42, n_jobs=-1
    )
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    random_search.fit(X_train, y_train)
    
    print(f"Best parameters: {random_search.best_params_}")
    train_auc = random_search.score(X_train, y_train)
    test_auc = random_search.score(X_test, y_test)
    print(f"[RandomSearch] Train AUC: {train_auc:.3f}, Test AUC: {test_auc:.3f}")
    
    p_hat = random_search.predict_proba(X)[:,1]
    df["p_hat"] = p_hat
    
    # (E) Macro Factor Integration.
    macro_factor_2026 = 1.0
    macro_factor_2027 = 1.1
    df["p_hat_adj_2026"] = np.minimum(1, df["p_hat"] * macro_factor_2026)
    df["p_hat_adj_2027"] = np.minimum(1, df["p_hat"] * macro_factor_2027)
    
    # (F) Monte Carlo Simulation for PD.
    df["PD_Jan2026"] = 0.0
    df["PD_Jan2027"] = 0.0
    n_loans = len(df)
    for i in range(n_loans):
        prob_2026 = df.loc[df.index[i], "p_hat_adj_2026"]
        prob_2027 = df.loc[df.index[i], "p_hat_adj_2027"]
        defaults_2026 = sum(np.random.rand(n_sims) < prob_2026)
        defaults_2027 = sum(np.random.rand(n_sims) < prob_2027)
        pd_2026 = defaults_2026 / n_sims
        pd_2027 = defaults_2027 / n_sims
        df.at[df.index[i], "PD_Jan2026"] = pd_2026
        df.at[df.index[i], "PD_Jan2027"] = pd_2027
    
    # (G) LGD, EAD and ECL Calculations.
    # LGD: if 'Recovery_Rate' exists, use (1 - Recovery_Rate), else assume constant 0.6.
    if "Recovery_Rate" in df.columns:
        df["LGD"] = 1 - df["Recovery_Rate"]
    else:
        df["LGD"] = 0.6
    # EAD: now assumed as half of Loan_Amount.
    df["EAD"] = 0.5 * df["Loan_Amount"]
    # ECL for each horizon.
    df["ECL_2026"] = df["PD_Jan2026"] * df["LGD"] * df["EAD"]
    df["ECL_2027"] = df["PD_Jan2027"] * df["LGD"] * df["EAD"]
    
    # (H) Set Through-The-Cycle PD.
    df["TTC_PD"] = df["PD_Jan2027"]
    
    # (I) Compute SHAP values and save summary plot.
    # Extract preprocessed data.
    preprocessed_X = random_search.best_estimator_.named_steps["prep"].transform(X)
    # Extract the underlying fitted XGBoost estimator from the calibrated classifier.
    xgb_model = random_search.best_estimator_.named_steps["clf"].calibrated_classifiers_[0].estimator
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(preprocessed_X)
    # Create and save SHAP summary plot.
    plt.figure()
    shap.summary_plot(
        shap_values, preprocessed_X, 
        feature_names=random_search.best_estimator_.named_steps["prep"].get_feature_names_out(), 
        show=False
    )
    shap_filename = "SHAP_summary.png"
    plt.savefig(shap_filename, bbox_inches='tight')
    plt.close()
    
    return df

def validate_pd_model_and_save_to_excel(df_result, output_excel="ValidationResults.xlsx"):
    """
    Computes and plots validation metrics:
      - AUC, Gini, KS (with ROC and KS plots)
      - PSI (with decile distribution bar chart)
      - Pearson correlation coefficient (bar chart)
      - Precision, Recall, F1 score (bar chart)
      - Additionally computes average LGD, EAD, and ECL for both horizons.
      - Inserts the SHAP summary plot.
    Writes all metrics and graphs into an Excel file.
    """
    y_true = df_result["Default_Flag"]
    y_scores = df_result["p_hat"]
    
    # AUC and Gini.
    auc_value = roc_auc_score(y_true, y_scores)
    gini_value = 2 * auc_value - 1
    print(f"AUC: {auc_value:.3f}, Gini: {gini_value:.3f}")
    
    # ROC Curve.
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    plt.figure(figsize=(6,6))
    plt.plot(fpr, tpr, label=f"ROC (AUC={auc_value:.2f})", color='blue')
    plt.plot([0,1], [0,1], color='red', linestyle='--')
    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate (FPR)")
    plt.ylabel("True Positive Rate (TPR)")
    plt.legend(loc="lower right")
    roc_filename = "ROC_curve.png"
    plt.savefig(roc_filename)
    plt.close()
    
    # KS Statistic and KS Plot.
    df_def = df_result[df_result["Default_Flag"]==1]["p_hat"].values
    df_nondef = df_result[df_result["Default_Flag"]==0]["p_hat"].values
    df_def_sorted = np.sort(df_def)
    df_nondef_sorted = np.sort(df_nondef)
    cum_def = np.arange(1, len(df_def_sorted)+1) / len(df_def_sorted)
    cum_nondef = np.arange(1, len(df_nondef_sorted)+1) / len(df_nondef_sorted)
    scores_all = np.concatenate([df_def_sorted, df_nondef_sorted])
    sorted_idx = np.argsort(scores_all)
    scores_sorted = scores_all[sorted_idx]
    cum_def_interp = np.interp(scores_sorted, df_def_sorted, cum_def)
    cum_nondef_interp = np.interp(scores_sorted, df_nondef_sorted, cum_nondef)
    ks_array = np.abs(cum_def_interp - cum_nondef_interp)
    ks_stat = np.max(ks_array)
    print(f"KS Statistic: {ks_stat:.3f}")
    
    plt.figure(figsize=(6,6))
    plt.plot(scores_sorted, cum_def_interp, label='Cumulative Defaulters', color='blue')
    plt.plot(scores_sorted, cum_nondef_interp, label='Cumulative Non-Defaulters', color='green')
    plt.title("KS Plot")
    plt.xlabel("Predicted PD Score (Sorted)")
    plt.ylabel("Cumulative Fraction")
    ks_max_idx = np.argmax(ks_array)
    score_ks = scores_sorted[ks_max_idx]
    plt.axvline(x=score_ks, color='red', linestyle='--', label=f"KS={ks_stat:.2f} at p_hat={score_ks:.2f}")
    plt.legend(loc="best")
    ks_filename = "KS_plot.png"
    plt.savefig(ks_filename)
    plt.close()
    
    # PSI Calculation.
    split = int(len(y_scores) / 2)
    expected = y_scores[:split]
    actual = y_scores[split:]
    psi_value, psi_exp, psi_act, psi_bins = compute_psi_details(expected, actual, numBins=10)
    print(f"PSI: {psi_value:.3f}")
    
    plt.figure(figsize=(8,6))
    x = np.arange(len(psi_bins))
    width = 0.35
    plt.bar(x - width/2, psi_exp, width, label="Expected", color='blue')
    plt.bar(x + width/2, psi_act, width, label="Actual", color='orange')
    plt.xlabel("Decile Bin (Probability Range)")
    plt.ylabel("Proportion")
    plt.title("PSI Decile Distribution")
    plt.xticks(x, psi_bins)
    plt.legend()
    psi_filename = "PSI_plot.png"
    plt.savefig(psi_filename)
    plt.close()
    
    # Pearson Correlation.
    pearson_corr = np.corrcoef(y_true, y_scores)[0,1]
    print(f"Pearson Correlation: {pearson_corr:.3f}")
    plt.figure(figsize=(4,2))
    plt.barh(["Pearson Corr"], [pearson_corr], color='purple')
    plt.xlim(0, 1)
    plt.title("Pearson Correlation")
    pearson_filename = "Pearson_plot.png"
    plt.savefig(pearson_filename)
    plt.close()
    
    # Precision, Recall, and F1 Score.
    y_pred = (y_scores >= 0.5).astype(int)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    print(f"Precision: {precision:.3f}, Recall: {recall:.3f}, F1 Score: {f1:.3f}")
    plt.figure(figsize=(6,4))
    metrics_names = ['Precision', 'Recall', 'F1 Score']
    metrics_values = [precision, recall, f1]
    plt.bar(metrics_names, metrics_values, color=['green', 'orange', 'blue'])
    plt.ylim(0,1)
    plt.title("Precision, Recall, F1 Score")
    prf_filename = "PRF_plot.png"
    plt.savefig(prf_filename)
    plt.close()
    
    # Additional Metrics: Average LGD, EAD, and ECL values.
    avg_lgd = df_result["LGD"].mean()
    avg_ead = df_result["EAD"].mean()
    avg_ecl_2026 = df_result["ECL_2026"].mean()
    avg_ecl_2027 = df_result["ECL_2027"].mean()
    print(f"Avg LGD: {avg_lgd:.3f}, Avg EAD: {avg_ead:.3f}, Avg ECL_2026: {avg_ecl_2026:.3f}, Avg ECL_2027: {avg_ecl_2027:.3f}")
    
    # Write all metrics and graphs into an Excel file.
    workbook = xlsxwriter.Workbook(output_excel)
    worksheet = workbook.add_worksheet("Model Validation")
    
    worksheet.write("A1", "Metric")
    worksheet.write("B1", "Value")
    all_metrics = [
        ("AUC", auc_value),
        ("Gini", gini_value),
        ("KS", ks_stat),
        ("PSI", psi_value),
        ("Pearson Correlation", pearson_corr),
        ("Precision", precision),
        ("Recall", recall),
        ("F1 Score", f1),
        ("Avg LGD", avg_lgd),
        ("Avg EAD", avg_ead),
        ("Avg ECL 2026", avg_ecl_2026),
        ("Avg ECL 2027", avg_ecl_2027)
    ]
    for i, (metric, value) in enumerate(all_metrics, start=2):
        worksheet.write(f"A{i}", metric)
        worksheet.write(f"B{i}", value)
    
    # Insert plots.
    worksheet.insert_image("D2", roc_filename)
    worksheet.insert_image("D20", ks_filename)
    worksheet.insert_image("D38", psi_filename)
    worksheet.insert_image("D56", pearson_filename)
    worksheet.insert_image("D74", prf_filename)
    worksheet.insert_image("D92", "SHAP_summary.png")
    
    workbook.close()
    print(f"\nValidation results saved to {output_excel}, including all metrics and graphs.")

if __name__ == "__main__":
    # Load raw data.
    excel_file = "FINAL_PORTFOLIO_2003_3D_WithDates.xlsx"
    df_loans = pd.read_excel(excel_file)
    
    # IMPORTANT: Convert Risk_Bucket from categorical to numeric.
    # Map A1 -> 1, A2 -> 2, B1 -> 3, B2 -> 4.
    risk_mapping = {"A1": 1, "A2": 2, "B1": 3, "B2": 4}
    df_loans["Risk_Bucket"] = df_loans["Risk_Bucket"].map(risk_mapping)
    
    # Define horizon dates.
    date_jan2026 = datetime.date(2026, 1, 1)
    date_jan2027 = datetime.date(2027, 1, 1)
    
    # Run PD modeling, simulation, and compute LGD, EAD, ECL & SHAP values.
    df_result = run_monte_carlo_pd(df_loans, date_2026=date_jan2026, date_2027=date_jan2027, n_sims=1000)
    
    # Save PD and credit risk results.
    out_file = "FINAL_PORTFOLIO_2003_with_TTC_PD.xlsx"
    df_result.to_excel(out_file, index=False)
    print(f"\nMonte Carlo PD and credit risk results saved to: {out_file}")
    
    # Validate model and generate Excel report with all metrics and graphs (including SHAP).
    validate_pd_model_and_save_to_excel(df_result, output_excel="ValidationResults.xlsx")
