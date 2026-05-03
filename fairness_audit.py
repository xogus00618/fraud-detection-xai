import shap
import lightgbm as lgb
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# 데이터 로드
X, y = shap.datasets.adult()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 기본 모델 학습
d_train = lgb.Dataset(X_train, label=y_train)
params = {'objective': 'binary', 'metric': 'binary_logloss', 'verbosity': -1}
model = lgb.train(params, d_train, num_boost_round=100)

# SHAP 분석
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)
shap_vals = shap_values[1] if isinstance(shap_values, list) else shap_values

shap.summary_plot(shap_vals, X)
shap.dependence_plot("Age", shap_vals, X, interaction_index="Education-Num")
shap.dependence_plot("Sex", shap_vals, X, interaction_index="Education-Num")

# Fairness through Unawareness: Sex 제거 후 재학습
X_blind = X.drop("Sex", axis=1)
X_train_b, X_test_b, y_train_b, _ = train_test_split(X_blind, y, test_size=0.2, random_state=42)
model_blind = lgb.train(params, lgb.Dataset(X_train_b, label=y_train_b), num_boost_round=100)

shap_vals_b = shap.TreeExplainer(model_blind).shap_values(X_blind)
shap_vals_b = shap_vals_b[1] if isinstance(shap_vals_b, list) else shap_vals_b
shap.summary_plot(shap_vals_b, X_blind)  # Relationship이 Sex 대타로 부상

# DPD 계산 함수
def calc_dpd(model, X, sensitive_col='Sex', thresh=0.5):
    prob = model.predict(X)
    pred = (prob >= thresh).astype(int)
    male = pred[X[sensitive_col] == 1].mean()
    female = pred[X[sensitive_col] == 0].mean()
    return male - female

dpd_base = calc_dpd(model, X_test)
print(f"기본 모델 DPD: {dpd_base:.4f}")

# Reweighing
def get_reweighing_weights(X, y, sensitive_col='Sex'):
    df = X.copy()
    df['label'] = pd.Series(y, index=df.index).astype(int)
    df[sensitive_col] = df[sensitive_col].astype(int)

    n = len(df)
    p_s = df[sensitive_col].value_counts() / n
    p_y = df['label'].value_counts() / n
    p_sy = df.groupby([sensitive_col, 'label']).size() / n

    weights = pd.Series(index=df.index, dtype=float)
    for (s, l), p in p_sy.items():
        mask = (df[sensitive_col] == s) & (df['label'] == l)
        weights[mask] = (p_s[s] * p_y[l]) / p if p > 0 else 1.0

    return weights.values

sample_weights = get_reweighing_weights(X_train, y_train)

# Sex 제거 + 가중치 적용 후 재학습
X_train_rw = X_train.drop('Sex', axis=1)
X_test_rw = X_test.drop('Sex', axis=1)
model_rw = lgb.train(params, lgb.Dataset(X_train_rw, label=y_train, weight=sample_weights), num_boost_round=100)

dpd_after = calc_dpd(model_rw, X_test_rw.assign(Sex=X_test['Sex']))
print(f"Reweighing 후 DPD: {dpd_after:.4f}")
print(f"개선율: {(dpd_base - dpd_after) / dpd_base * 100:.1f}%")

# 결과 요약
results = pd.DataFrame({
    '모델': ['기본 LGBM', 'Sex 제거', 'Reweighing'],
    'AUC': [
        roc_auc_score(y_test, model.predict(X_test)),
        roc_auc_score(y_test, model_blind.predict(X_test_b)),
        roc_auc_score(y_test, model_rw.predict(X_test_rw))
    ],
    'DPD': [dpd_base, calc_dpd(model_blind, X_test_b.assign(Sex=X_test['Sex'])), dpd_after]
})
print(results.to_string(index=False))
