"""House Prices (Ames): predict log(SalePrice). Metric: RMSE on log price.

Pipeline: drop 2 documented outliers -> fill missing values by meaning -> engineered features
-> one-hot + skew-corrected numeric copy for linear models -> 5-fold CV of
Lasso, ElasticNet, Kernel Ridge, Gradient Boosting, LightGBM, XGBoost, CatBoost
-> blend weights fitted on out-of-fold predictions (non-negative, sum to 1).

Usage: python3 src/model.py <data dir> <out dir>
"""
import sys, json, warnings
import numpy as np, pandas as pd
from scipy.optimize import nnls
from scipy.stats import skew
from scipy.special import boxcox1p
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import Lasso, ElasticNet
from sklearn.kernel_ridge import KernelRidge
from sklearn.ensemble import GradientBoostingRegressor
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostRegressor

warnings.filterwarnings("ignore")
DATA, OUT = sys.argv[1], sys.argv[2]
train = pd.read_csv(f"{DATA}/train.csv"); test = pd.read_csv(f"{DATA}/test.csv")

# The dataset author recommends removing these: huge houses sold cheaply (partial sales).
train = train[~((train.GrLivArea > 4000) & (train.SalePrice < 300000))].reset_index(drop=True)
y = np.log1p(train.SalePrice.values)
n = len(train)
full = pd.concat([train.drop(columns="SalePrice"), test], ignore_index=True)
ids = test.Id.values
full = full.drop(columns="Id")

# --- Missing values: NA usually means "none" for these ---
none_cols = ["PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu", "GarageType", "GarageFinish",
             "GarageQual", "GarageCond", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1",
             "BsmtFinType2", "MasVnrType"]
for c in none_cols:
    full[c] = full[c].fillna("None")
zero_cols = ["GarageYrBlt", "GarageArea", "GarageCars", "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF",
             "TotalBsmtSF", "BsmtFullBath", "BsmtHalfBath", "MasVnrArea"]
for c in zero_cols:
    full[c] = full[c].fillna(0)
full["LotFrontage"] = full.groupby("Neighborhood")["LotFrontage"].transform(lambda s: s.fillna(s.median()))
full = full.drop(columns=["Utilities"])  # one non-AllPub row in train, none in test
full["Functional"] = full["Functional"].fillna("Typ")
for c in full.columns[full.isna().any()]:
    full[c] = full[c].fillna(full[c].mode()[0])

# --- Ordinal quality scales as numbers (kept also as categories via one-hot below) ---
qual = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
for c in ["ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC", "KitchenQual",
          "FireplaceQu", "GarageQual", "GarageCond", "PoolQC"]:
    full[c + "_n"] = full[c].map(qual).fillna(0)
full["BsmtExposure_n"] = full.BsmtExposure.map({"None": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4}).fillna(0)
fin = {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6}
full["BsmtFinType1_n"] = full.BsmtFinType1.map(fin).fillna(0)
full["GarageFinish_n"] = full.GarageFinish.map({"None": 0, "Unf": 1, "RFn": 2, "Fin": 3}).fillna(0)

# --- Engineered features ---
full["TotalSF"] = full.TotalBsmtSF + full["1stFlrSF"] + full["2ndFlrSF"]
full["TotalBath"] = full.FullBath + 0.5 * full.HalfBath + full.BsmtFullBath + 0.5 * full.BsmtHalfBath
full["TotalPorch"] = full.OpenPorchSF + full.EnclosedPorch + full["3SsnPorch"] + full.ScreenPorch + full.WoodDeckSF
full["Age"] = full.YrSold - full.YearBuilt
full["RemodAge"] = full.YrSold - full.YearRemodAdd
full["Remodeled"] = (full.YearRemodAdd != full.YearBuilt).astype(int)
full["IsNew"] = (full.YrSold == full.YearBuilt).astype(int)
full["QualSF"] = full.OverallQual * full.GrLivArea
full["QualTotalSF"] = full.OverallQual * full.TotalSF
full["HasPool"] = (full.PoolArea > 0).astype(int)
full["Has2nd"] = (full["2ndFlrSF"] > 0).astype(int)
full["HasGarage"] = (full.GarageArea > 0).astype(int)
full["HasBsmt"] = (full.TotalBsmtSF > 0).astype(int)
full["HasFireplace"] = (full.Fireplaces > 0).astype(int)
full["OverallScore"] = full.OverallQual * full.OverallCond
full["KitchenScore"] = full.KitchenAbvGr * full.KitchenQual_n
full["GarageScore"] = full.GarageArea * full.GarageQual_n
for c in ["MSSubClass", "MoSold", "YrSold"]:  # numbers that are really categories
    full[c] = full[c].astype(str)

cat_cols = full.select_dtypes("object").columns.tolist()
num_cols = [c for c in full.columns if c not in cat_cols]

# Tree models: label-encoded categories, raw numbers.
T = full.copy()
for c in cat_cols:
    T[c] = T[c].astype("category").cat.codes

# Linear models: Box-Cox on skewed numerics + one-hot.
L = full.copy()
sk = L[num_cols].apply(lambda s: skew(s)).abs()
for c in sk[sk > 0.75].index:
    if L[c].min() >= 0:
        L[c] = boxcox1p(L[c], 0.15)
L = pd.get_dummies(L, columns=cat_cols, dtype=float)
L = L.loc[:, L.iloc[:n].std() > 0]  # drop columns constant in train

LT, LX = L.iloc[:n].values, L.iloc[n:].values
TT, TX = T.iloc[:n], T.iloc[n:]
print("features: linear", L.shape[1], "trees", T.shape[1], flush=True)

models = {
    "lasso": ("L", lambda: make_pipeline(RobustScaler(), Lasso(alpha=0.0005, max_iter=50000, random_state=1))),
    "enet": ("L", lambda: make_pipeline(RobustScaler(), ElasticNet(alpha=0.0005, l1_ratio=0.9, max_iter=50000, random_state=3))),
    "krr": ("L", lambda: make_pipeline(RobustScaler(), KernelRidge(alpha=0.6, kernel="polynomial", degree=2, coef0=2.5))),
    "gbr": ("T", lambda: GradientBoostingRegressor(n_estimators=3000, learning_rate=0.02, max_depth=4, max_features="sqrt",
                                                   min_samples_leaf=15, min_samples_split=10, loss="huber", subsample=0.8, random_state=5)),
    "lgb": ("T", lambda: lgb.LGBMRegressor(n_estimators=4000, learning_rate=0.01, num_leaves=6, max_bin=200, bagging_fraction=0.75,
                                           bagging_freq=5, feature_fraction=0.25, min_data_in_leaf=6, lambda_l2=0.5, verbose=-1, random_state=7)),
    "xgb": ("T", lambda: xgb.XGBRegressor(n_estimators=3500, learning_rate=0.01, max_depth=4, subsample=0.7, colsample_bytree=0.3,
                                          min_child_weight=1.5, reg_lambda=0.8, reg_alpha=0.005, random_state=9, n_jobs=2)),
    "cat": ("T", lambda: CatBoostRegressor(iterations=3000, learning_rate=0.03, depth=6, l2_leaf_reg=3, verbose=0, random_seed=11, thread_count=2)),
}

kf = KFold(5, shuffle=True, random_state=42)
oof = {k: np.zeros(n) for k in models}; pred = {}
rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
scores = {}
for name, (kind, make) in models.items():
    Xtr, Xte = (LT, LX) if kind == "L" else (TT, TX)
    for tr, va in kf.split(LT):
        m = make()
        m.fit(Xtr[tr] if kind == "L" else Xtr.iloc[tr], y[tr])
        oof[name][va] = m.predict(Xtr[va] if kind == "L" else Xtr.iloc[va])
    m = make(); m.fit(Xtr, y); pred[name] = m.predict(Xte)
    scores[name] = rmse(y, oof[name])
    print(f"{name:6s} CV RMSE(log) {scores[name]:.5f}", flush=True)

names = list(models)
O = np.column_stack([oof[k] for k in names]); P = np.column_stack([pred[k] for k in names])
w, _ = nnls(O, y); w = w / w.sum()
blend_oof = O @ w
scores["blend"] = rmse(y, blend_oof)
print("weights", dict(zip(names, np.round(w, 3))))
print(f"BLEND  CV RMSE(log) {scores['blend']:.5f}")
# Note: weights are fitted on the same OOF predictions they are scored on, so the blend CV is slightly optimistic.

eq = O.mean(1); scores["equal_avg"] = rmse(y, eq)
print(f"EQUAL  CV RMSE(log) {scores['equal_avg']:.5f}")

final = np.expm1(P @ w)
pd.DataFrame({"Id": ids, "SalePrice": final}).to_csv(f"{OUT}/submission_blend.csv", index=False)
pd.DataFrame({"Id": ids, "SalePrice": np.expm1(P.mean(1))}).to_csv(f"{OUT}/submission_equal.csv", index=False)
json.dump({"cv_rmse_log": scores, "weights": dict(zip(names, map(float, w)))}, open(f"{OUT}/results-cv.json", "w"), indent=1)
print("wrote", OUT)
