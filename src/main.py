"""Reproduce the MATH 6761 hospital readmission analysis."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split, GridSearchCV, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from scipy import stats

from ridge_scratch import RidgeScratch

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"
FIGURES.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

def load_and_prepare(cost_path, readmission_path):
    cost = pd.read_csv(cost_path, low_memory=False)
    visits = pd.read_csv(readmission_path, low_memory=False)
    cost["Fiscal Year Begin Date"] = pd.to_datetime(cost["Fiscal Year Begin Date"])
    cost["Fiscal Year End Date"] = pd.to_datetime(cost["Fiscal Year End Date"])
    cost["Reporting Days"] = (cost["Fiscal Year End Date"] - cost["Fiscal Year Begin Date"]).dt.days
    annual = cost[cost["Reporting Days"].between(350, 380)].copy()

    hwr = visits[visits["Measure ID"] == "Hybrid_HWR"].copy()
    hwr["Score"] = pd.to_numeric(hwr["Score"], errors="coerce")
    hwr = hwr.dropna(subset=["Score"]).copy()

    annual = annual.dropna(subset=[
        "Total Days Title XIX",
        "Total Days (V + XVIII + XIX + Unknown)"
    ]).copy()
    annual["medicaid_share"] = (
        annual["Total Days Title XIX"] /
        annual["Total Days (V + XVIII + XIX + Unknown)"]
    )
    annual["CCN"] = annual["Provider CCN"].astype(str).str.zfill(6)
    hwr["CCN"] = hwr["Facility ID"].astype(str).str.zfill(6)

    merged = annual.merge(
        hwr, on="CCN", how="inner", validate="one_to_one",
        suffixes=("_cost", "_hwr")
    )
    sth = merged[merged["CCN Facility Type"] == "STH"].copy()
    columns = [
        "Provider CCN", "Score", "medicaid_share", "Number of Beds",
        "Total Days (V + XVIII + XIX + Unknown)",
        "Total Discharges (V + XVIII + XIX + Unknown)", "Total Costs",
        "FTE - Employees on Payroll", "Rural Versus Urban", "Type of Control"
    ]
    data = sth[columns].copy()
    return cost, visits, sth, data

def metrics(y, pred):
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "MAE": float(mean_absolute_error(y, pred)),
        "R2": float(r2_score(y, pred))
    }

def main(cost_path=DATA/"CostReport_2024_Final.csv",
         readmission_path=DATA/"Unplanned_Hospital_Visits-Hospital.csv"):
    cost, visits, sth, data = load_and_prepare(cost_path, readmission_path)
    print(f"Final short-term hospital sample: {len(data):,}")
    X = data.drop(columns=["Provider CCN", "Score"])
    y = data["Score"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, shuffle=True
    )

    numeric = [
        "medicaid_share", "Number of Beds",
        "Total Days (V + XVIII + XIX + Unknown)",
        "Total Discharges (V + XVIII + XIX + Unknown)",
        "Total Costs", "FTE - Employees on Payroll"
    ]
    categorical = ["Rural Versus Urban", "Type of Control"]
    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical)
    ])

    fitted = {}
    baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)
    fitted["Baseline"] = baseline
    ols = Pipeline([("preprocessor", clone(preprocessor)),
                    ("regressor", LinearRegression())]).fit(X_train, y_train)
    fitted["OLS"] = ols

    ridge_pipe = Pipeline([("preprocessor", clone(preprocessor)),
                           ("regressor", Ridge())])
    ridge_search = GridSearchCV(
        ridge_pipe, {"regressor__alpha":[0.01,0.1,1,10,100,1000]},
        cv=KFold(n_splits=5, shuffle=False), scoring="neg_mean_squared_error",
        n_jobs=-1
    ).fit(X_train, y_train)
    ridge = ridge_search.best_estimator_
    fitted["Ridge"] = ridge

    # Log-transformed Ridge; transform only continuous size/financial variables.
    log_cols = ["Number of Beds", "Total Days (V + XVIII + XIX + Unknown)",
                "Total Discharges (V + XVIII + XIX + Unknown)", "Total Costs",
                "FTE - Employees on Payroll"]
    X_train_log, X_test_log = X_train.copy(), X_test.copy()
    for col in log_cols:
        X_train_log[col] = np.log1p(X_train_log[col])
        X_test_log[col] = np.log1p(X_test_log[col])
    shared_cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    log_ridge_search = GridSearchCV(
        Pipeline([("preprocessor", clone(preprocessor)), ("regressor", Ridge())]),
        {"regressor__alpha":[0.01,0.1,1,10,100,1000]},
        cv=shared_cv, scoring="neg_mean_squared_error", n_jobs=-1
    ).fit(X_train_log, y_train)
    log_ridge = log_ridge_search.best_estimator_
    fitted["Log-transformed Ridge"] = (log_ridge, X_test_log)

    rf_pipe = Pipeline([("preprocessor", clone(preprocessor)),
                        ("regressor", RandomForestRegressor(
                            random_state=SEED, n_jobs=-1))])
    rf_search = GridSearchCV(
        rf_pipe,
        {"regressor__n_estimators":[200,500],
         "regressor__max_depth":[None,10,20],
         "regressor__min_samples_leaf":[1,5]},
        cv=5, scoring="neg_mean_squared_error", n_jobs=-1
    ).fit(X_train, y_train)
    rf = rf_search.best_estimator_
    fitted["Random Forest"] = rf

    rows, predictions = [], {}
    for name, model in fitted.items():
        if name == "Log-transformed Ridge":
            estimator, x_eval = model
        else:
            estimator, x_eval = model, X_test
        pred = estimator.predict(x_eval)
        predictions[name] = np.asarray(pred)
        rows.append({"Model":name, **metrics(y_test,pred)})
    results = pd.DataFrame(rows)
    base_rmse = results.loc[results.Model=="Baseline","RMSE"].iloc[0]
    results["RMSE Improvement (%)"] = (base_rmse-results.RMSE)/base_rmse*100
    results.to_csv(RESULTS/"model_comparison.csv", index=False)
    print("\nMODEL PERFORMANCE")
    print(results.round(4).to_string(index=False))
    print("\nSelected Ridge alpha:", ridge_search.best_params_["regressor__alpha"])
    print("Selected log-Ridge alpha:", log_ridge_search.best_params_["regressor__alpha"])
    print("Random Forest parameters:", rf_search.best_params_)
    print("Random Forest grid CV RMSE:", np.sqrt(-rf_search.best_score_))

    # From-scratch Ridge verification on the fitted Ridge pipeline.
    Xtr = np.asarray(ridge.named_steps["preprocessor"].transform(X_train))
    Xte = np.asarray(ridge.named_steps["preprocessor"].transform(X_test))
    custom = RidgeScratch(alpha=ridge.named_steps["regressor"].alpha).fit(Xtr, np.asarray(y_train))
    sklearn_ridge = ridge.named_steps["regressor"]
    verification = {
        "max_coefficient_difference": float(np.max(np.abs(custom.coef_ - sklearn_ridge.coef_))),
        "intercept_difference": float(abs(custom.intercept_ - sklearn_ridge.intercept_)),
        "max_prediction_difference": float(np.max(np.abs(custom.predict(Xte)-ridge.predict(X_test))))
    }
    (RESULTS/"ridge_verification.json").write_text(json.dumps(verification, indent=2))
    print("\nRIDGE FROM-SCRATCH VERIFICATION")
    print(json.dumps(verification, indent=2))

    # Permutation importance
    pi = permutation_importance(rf, X_test, y_test, n_repeats=20,
                                random_state=SEED,
                                scoring="neg_root_mean_squared_error", n_jobs=-1)
    imp = pd.DataFrame({"Feature":X_test.columns,
                        "Importance":pi.importances_mean,
                        "Std":pi.importances_std}).sort_values("Importance",ascending=False)
    imp.to_csv(RESULTS/"permutation_importance.csv",index=False)

    # Main report figures
    plt.figure(figsize=(9,6))
    sns.regplot(data=sth, x="medicaid_share", y="Score",
                scatter_kws={"alpha":0.35})
    plt.title("Medicaid Patient-Day Share vs. Hospital Readmission Score")
    plt.xlabel("Medicaid Patient-Day Share")
    plt.ylabel("Hospital-Wide Readmission Score")
    plt.tight_layout()
    plt.savefig(FIGURES/"medicaid_share_vs_hwr.png",dpi=200)
    plt.close()

    plt.figure(figsize=(9,6))
    sns.histplot(data=sth,x="Score",bins=30,kde=True)
    plt.title("Distribution of Hospital-Wide Readmission Scores")
    plt.xlabel("Hospital-Wide Readmission Score")
    plt.ylabel("Number of Hospitals")
    plt.tight_layout()
    plt.savefig(FIGURES/"hwr_score_distribution.png",dpi=200)
    plt.close()

    corr_cols = ["Number of Beds",
                 "Total Discharges (V + XVIII + XIX + Unknown)",
                 "Total Days (V + XVIII + XIX + Unknown)",
                 "FTE - Employees on Payroll", "Cost of Uncompensated Care",
                 "Total Unreimbursed and Uncompensated Care","Total Costs",
                 "medicaid_share"]
    corr = sth[corr_cols].corr()
    plt.figure(figsize=(12,9))
    sns.heatmap(corr,annot=True,cmap="coolwarm",center=0,fmt=".2f",linewidths=.5)
    plt.title("Correlation Matrix of Hospital Characteristics")
    plt.tight_layout()
    plt.savefig(FIGURES/"hospital_characteristics_correlation.png",dpi=200)
    plt.close()

    plt.figure(figsize=(8,6))
    plt.scatter(y_test,predictions["Random Forest"],alpha=.5)
    plt.plot([y_test.min(),y_test.max()],[y_test.min(),y_test.max()],linestyle="--")
    plt.xlabel("Actual HWR Score")
    plt.ylabel("Predicted HWR Score")
    plt.title("Random Forest: Actual vs. Predicted HWR Scores")
    plt.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(FIGURES/"random_forest_actual_vs_predicted.png",dpi=200)
    plt.close()

    # Group comparison using the 75th percentile cutoff.
    cutoff = data["medicaid_share"].quantile(.75)
    high = data.loc[data.medicaid_share >= cutoff,"Score"]
    low = data.loc[data.medicaid_share < cutoff,"Score"]
    t_stat,p_value = stats.ttest_ind(high,low,equal_var=False)
    diff = high.mean()-low.mean()
    se = np.sqrt(high.var(ddof=1)/len(high)+low.var(ddof=1)/len(low))
    df = (high.var(ddof=1)/len(high)+low.var(ddof=1)/len(low))**2 / (
        (high.var(ddof=1)/len(high))**2/(len(high)-1) +
        (low.var(ddof=1)/len(low))**2/(len(low)-1))
    crit = stats.t.ppf(.975,df)
    group = {"cutoff":float(cutoff),"high_n":int(len(high)),"lower_n":int(len(low)),
             "high_mean":float(high.mean()),"lower_mean":float(low.mean()),
             "difference":float(diff),"t_statistic":float(t_stat),"p_value":float(p_value),
             "ci_lower":float(diff-crit*se),"ci_upper":float(diff+crit*se)}
    (RESULTS/"group_comparison.json").write_text(json.dumps(group,indent=2))
    print("\nGROUP COMPARISON")
    print(json.dumps(group,indent=2))

    # Paired bootstrap comparisons on the held-out test set; fitted models held fixed.
    rng = np.random.default_rng(SEED)
    boot_rows = []
    for comparator in ["Baseline","Ridge","Log-transformed Ridge"]:
        comp_pred = predictions[comparator]
        improvements=[]
        for _ in range(5000):
            idx=rng.choice(len(y_test),size=len(y_test),replace=True)
            comp_rmse=np.sqrt(np.mean((np.asarray(y_test)[idx]-comp_pred[idx])**2))
            rf_rmse=np.sqrt(np.mean((np.asarray(y_test)[idx]-predictions["Random Forest"][idx])**2))
            improvements.append(comp_rmse-rf_rmse)
        point=(np.sqrt(np.mean((np.asarray(y_test)-comp_pred)**2))-
               np.sqrt(np.mean((np.asarray(y_test)-predictions["Random Forest"])**2)))
        lo,hi=np.percentile(improvements,[2.5,97.5])
        boot_rows.append({"Comparison":f"Random Forest vs. {comparator}",
                          "Observed RMSE improvement":float(point),
                          "CI lower":float(lo),"CI upper":float(hi)})
    pd.DataFrame(boot_rows).to_csv(RESULTS/"paired_bootstrap.csv",index=False)

    print(f"\nFiles written to {RESULTS} and {FIGURES}")
    return results

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--cost-report",type=Path,default=DATA/"CostReport_2024_Final.csv")
    parser.add_argument("--readmissions",type=Path,default=DATA/"Unplanned_Hospital_Visits-Hospital.csv")
    args=parser.parse_args()
    main(args.cost_report,args.readmissions)
