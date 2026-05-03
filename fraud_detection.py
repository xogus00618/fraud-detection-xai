import pandas as pd
import numpy as np
import lightgbm as lgb
import shap
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (confusion_matrix, classification_report, 
                            roc_curve, roc_auc_score, precision_recall_curve)
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

import os
os.environ['LOKY_MAX_CPU_COUNT'] = '1'

# 1. 데이터 로드
file_path = 'Fraudulent_E-Commerce_Transaction_Data_2.csv'
df = pd.read_csv(file_path)

print(f"원본 데이터: {len(df)} rows")
print(f"사기 비율: {df['Is Fraudulent'].mean()*100:.2f}%")

# 2. 전처리
df = df[df['Customer Age'] > 0]
print(f"이상치 제거 후: {len(df)} rows")

# 불필요 컬럼 제거
drop_cols = ['Transaction ID', 'Customer ID', 'Transaction Date',
             'Shipping Address', 'Billing Address', 'Customer Location', 
             'IP Address']

df_clean = df.drop(columns=drop_cols)

X = df_clean.drop('Is Fraudulent', axis=1)
y = df_clean['Is Fraudulent']

print(f"\n사용 변수 (원본):")
print(X.columns.tolist())

cat_features = ['Payment Method', 'Product Category', 'Device Used']

X_encoded = pd.get_dummies(X, columns=cat_features, drop_first=False)
feature_names = X_encoded.columns.tolist()

print(f"\n최종 feature 수: {len(feature_names)}")

# 3. Train/Valid/Test Split
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=26, stratify=y
)

X_train, X_valid, y_train, y_valid = train_test_split(
    X_train_full, y_train_full, test_size=0.375, random_state=26, stratify=y_train_full
)

print(f"\nTrain: {len(X_train)} ({len(X_train)/len(df)*100:.1f}%)")
print(f"Valid: {len(X_valid)} ({len(X_valid)/len(df)*100:.1f}%)")
print(f"Test: {len(X_test)} ({len(X_test)/len(df)*100:.1f}%)")

# 4. Logistic Regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

log_model = LogisticRegression(max_iter=1000, random_state=26)
print("\n[Logistic] Training...")
log_model.fit(X_train_scaled, y_train)

log_pred_prob = log_model.predict_proba(X_test_scaled)[:, 1]
log_pred = log_model.predict(X_test_scaled)

log_coef = pd.DataFrame({
    'Feature': feature_names,
    'Coef_Abs': np.abs(log_model.coef_[0]),
    'Coef_Real': log_model.coef_[0]
}).sort_values(by='Coef_Abs', ascending=False).reset_index(drop=True)
log_coef['Log_Rank'] = range(1, len(log_coef) + 1)

print("\n[Logistic] Top 10 Features:")
print(log_coef.head(10)[['Feature', 'Log_Rank', 'Coef_Abs']])

# 5. LightGBM
lgb_train = lgb.Dataset(X_train, label=y_train)
lgb_valid = lgb.Dataset(X_valid, label=y_valid, reference=lgb_train)

params = {
    'objective': 'binary',
    'metric': 'auc',
    'learning_rate': 0.05,
    'num_leaves': 50,
    'max_depth': 19,
    'min_child_samples': 100,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'lambda_l1': 0.1,
    'lambda_l2': 0.1,
    'is_unbalance': True,
    'verbose': -1
}

lgb_model = lgb.train(
    params,
    lgb_train,
    num_boost_round=2000,
    valid_sets=[lgb_valid],
    callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
)

print(f"\nBest iteration: {lgb_model.best_iteration}")
print(f"Best AUC: {lgb_model.best_score['valid_0']['auc']:.4f}")

lgb_pred_prob = lgb_model.predict(X_test, num_iteration=lgb_model.best_iteration)

# 6. SHAP
explainer = shap.TreeExplainer(lgb_model)
shap_values = explainer.shap_values(X_train)

if isinstance(shap_values, list):
    shap_vals = shap_values[1]
else:
    shap_vals = shap_values

shap_imp = pd.DataFrame({
    'Feature': feature_names,
    'SHAP_Imp': np.abs(shap_vals).mean(axis=0)
}).sort_values(by='SHAP_Imp', ascending=False).reset_index(drop=True)
shap_imp['SHAP_Rank'] = range(1, len(shap_imp) + 1)

print("\n[SHAP] Top 10 Features:")
print(shap_imp.head(10)[['Feature', 'SHAP_Rank', 'SHAP_Imp']])

# 7. Threshold 최적화
fpr, tpr, thresholds = roc_curve(y_test, lgb_pred_prob)
youden_j = tpr - fpr
best_idx = np.argmax(youden_j)
best_threshold = thresholds[best_idx]

print(f"\n[Best Threshold] {best_threshold:.4f}")
print(f"Youden's J: {youden_j[best_idx]:.4f}")

lgb_pred = (lgb_pred_prob >= best_threshold).astype(int)

# 8. 성능 평가
def evaluate_model(y_true, y_pred, y_pred_prob, model_name):
    print(f"\n{'='*50}")
    print(f"{model_name} Performance")
    print(f"{'='*50}")
    
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    # F2-score
    beta = 2
    f2 = (1 + beta**2) * (precision * recall) / (beta**2 * precision + recall) if (precision + recall) > 0 else 0
    
    auc = roc_auc_score(y_true, y_pred_prob)
    
    print(f"Accuracy:    {accuracy:.4f}")
    print(f"Precision:   {precision:.4f}")
    print(f"Recall:      {recall:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"F1-score:    {f1:.4f}")
    print(f"F2-score:    {f2:.4f}")
    print(f"AUC:         {auc:.4f}")
    
    print(f"\nConfusion Matrix:")
    print(f"              Predicted")
    print(f"              Neg    Pos")
    print(f"Actual Neg  {tn:5d}  {fp:5d}")
    print(f"       Pos  {fn:5d}  {tp:5d}")
    
    return {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'Specificity': specificity,
        'F1': f1,
        'F2': f2,
        'AUC': auc,
        'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp
    }

log_metrics = evaluate_model(y_test, log_pred, log_pred_prob, "Logistic Regression")
lgb_metrics = evaluate_model(y_test, lgb_pred, lgb_pred_prob, "LightGBM")

# 성능 비교 표
print("\n" + "="*70)
print("Performance Comparison Table")
print("="*70)

metrics_df = pd.DataFrame({
    'Metric': ['Accuracy', 'Precision', 'Recall', 'Specificity', 'F1', 'F2', 'AUC'],
    'Logistic': [
        log_metrics['Accuracy'],
        log_metrics['Precision'],
        log_metrics['Recall'],
        log_metrics['Specificity'],
        log_metrics['F1'],
        log_metrics['F2'],
        log_metrics['AUC']
    ],
    'LightGBM': [
        lgb_metrics['Accuracy'],
        lgb_metrics['Precision'],
        lgb_metrics['Recall'],
        lgb_metrics['Specificity'],
        lgb_metrics['F1'],
        lgb_metrics['F2'],
        lgb_metrics['AUC']
    ]
})

print(metrics_df.to_string(index=False))
metrics_df.to_csv('performance_comparison.csv', index=False)

# 9. 순위 비교
comparison = pd.merge(
    log_coef[['Feature', 'Log_Rank', 'Coef_Abs']], 
    shap_imp[['Feature', 'SHAP_Rank', 'SHAP_Imp']], 
    on='Feature'
)
comparison['Rank_Diff'] = np.abs(comparison['Log_Rank'] - comparison['SHAP_Rank'])
comparison = comparison.sort_values(by='Rank_Diff', ascending=False)

print("\n" + "="*70)
print("Feature Importance Rank Comparison (Top 10 Differences)")
print("="*70)
print(comparison.head(10).to_string(index=False))

comparison.to_csv('feature_comparison.csv', index=False)

# 10. 시각화
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# SHAP Summary Plot
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_vals, X_train, feature_names=feature_names, show=False)
plt.title("SHAP Feature Importance (LightGBM)")
plt.tight_layout()
plt.savefig('shap_summary.png', dpi=300, bbox_inches='tight')
plt.show()

# ROC Curve
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, 'b-', label=f'LightGBM (AUC={lgb_metrics["AUC"]:.4f})')
plt.plot([0, 1], [0, 1], 'k--', label='Random')
plt.scatter(fpr[best_idx], tpr[best_idx], c='red', s=100, 
           label=f'Best Threshold={best_threshold:.3f}')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n" + "="*70)
print("="*70)
print("생성된 파일:")
print("  - performance_comparison.csv")
print("  - feature_comparison.csv")
print("  - shap_summary.png")
print("  - roc_curve.png")

# 11. Deep Dive Analysis - SHAP Dependence Plots
print("\n" + "="*70)
print("Deep Dive Analysis")
print("="*70)

# (1) Transaction Hour Dependence Plot
plt.figure(figsize=(10, 6))
shap.dependence_plot(
    "Transaction Hour",
    shap_vals,
    X_train,
    feature_names=feature_names,
    show=False
)
plt.title("SHAP Dependence Plot: Transaction Hour")
plt.tight_layout()
plt.savefig('dependence_transaction_hour.png', dpi=300, bbox_inches='tight')
plt.show()

# (2) Quantity Dependence Plot
plt.figure(figsize=(10, 6))
shap.dependence_plot(
    "Quantity",
    shap_vals,
    X_train,
    feature_names=feature_names,
    show=False
)
plt.title("SHAP Dependence Plot: Quantity")
plt.tight_layout()
plt.savefig('dependence_quantity.png', dpi=300, bbox_inches='tight')
plt.show()

# (3) Transaction Amount Dependence Plot
plt.figure(figsize=(10, 6))
shap.dependence_plot(
    "Transaction Amount",
    shap_vals,
    X_train,
    feature_names=feature_names,
    show=False
)
plt.title("SHAP Dependence Plot: Transaction Amount")
plt.tight_layout()
plt.savefig('dependence_transaction_amount.png', dpi=300, bbox_inches='tight')
plt.show()

# 12. 실제 데이터 패턴 분석
print("\n" + "="*70)
print("실제 데이터 패턴 분석")
print("="*70)

# (1) 시간대별 사기율
print("\n[1] 시간대별 사기율:")
hour_analysis = df.groupby('Transaction Hour')['Is Fraudulent'].agg([
    ('Fraud_Rate', 'mean'),
    ('Count', 'count'),
    ('Fraud_Count', 'sum')
]).reset_index()
hour_analysis['Fraud_Rate'] = hour_analysis['Fraud_Rate'] * 100  # %로 변환

# 시간대 그룹화 (0-6, 6-12, 12-18, 18-24)
def hour_group(hour):
    if 0 <= hour < 6:
        return '0-6시 (심야)'
    elif 6 <= hour < 12:
        return '6-12시 (오전)'
    elif 12 <= hour < 18:
        return '12-18시 (오후)'
    else:
        return '18-24시 (저녁)'

hour_grouped = df.copy()
hour_grouped['Hour_Group'] = hour_grouped['Transaction Hour'].apply(hour_group)
hour_group_stats = hour_grouped.groupby('Hour_Group')['Is Fraudulent'].agg([
    ('Fraud_Rate', 'mean'),
    ('Count', 'count'),
    ('Fraud_Count', 'sum')
]).reset_index()
hour_group_stats['Fraud_Rate'] = hour_group_stats['Fraud_Rate'] * 100

print("\n시간대 그룹별 사기율:")
print(hour_group_stats.to_string(index=False))

# 시각화
plt.figure(figsize=(12, 6))
plt.bar(hour_analysis['Transaction Hour'], hour_analysis['Fraud_Rate'], 
        color='steelblue', alpha=0.7)
plt.xlabel('Transaction Hour')
plt.ylabel('Fraud Rate (%)')
plt.title('Fraud Rate by Transaction Hour')
plt.xticks(range(0, 24))
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('fraud_by_hour.png', dpi=300, bbox_inches='tight')
plt.show()

# (2) 수량별 사기율
print("\n[2] 수량별 사기율:")
quantity_analysis = df.groupby('Quantity')['Is Fraudulent'].agg([
    ('Fraud_Rate', 'mean'),
    ('Count', 'count'),
    ('Fraud_Count', 'sum')
]).reset_index()
quantity_analysis['Fraud_Rate'] = quantity_analysis['Fraud_Rate'] * 100

# 수량 5개 이상은 '5+' 그룹으로
quantity_grouped = df.copy()
quantity_grouped['Quantity_Group'] = quantity_grouped['Quantity'].apply(
    lambda x: '5+' if x >= 5 else str(int(x))
)
quantity_group_stats = quantity_grouped.groupby('Quantity_Group')['Is Fraudulent'].agg([
    ('Fraud_Rate', 'mean'),
    ('Count', 'count'),
    ('Fraud_Count', 'sum')
]).reset_index()
quantity_group_stats['Fraud_Rate'] = quantity_group_stats['Fraud_Rate'] * 100

print("\n수량별 사기율:")
print(quantity_group_stats.to_string(index=False))

# 시각화
plt.figure(figsize=(10, 6))
plt.bar(quantity_analysis['Quantity'], quantity_analysis['Fraud_Rate'],
        color='coral', alpha=0.7)
plt.xlabel('Quantity')
plt.ylabel('Fraud Rate (%)')
plt.title('Fraud Rate by Quantity')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('fraud_by_quantity.png', dpi=300, bbox_inches='tight')
plt.show()

# (3) 금액 구간별 사기율
print("\n[3] 금액 구간별 사기율:")
df_amount = df.copy()
df_amount['Amount_Bin'] = pd.qcut(
    df_amount['Transaction Amount'], 
    q=5, 
    labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'],
    duplicates='drop'
)

amount_analysis = df_amount.groupby('Amount_Bin')['Is Fraudulent'].agg([
    ('Fraud_Rate', 'mean'),
    ('Count', 'count'),
    ('Fraud_Count', 'sum')
]).reset_index()
amount_analysis['Fraud_Rate'] = amount_analysis['Fraud_Rate'] * 100

print("\n금액 구간별 사기율:")
print(amount_analysis.to_string(index=False))

# 시각화
plt.figure(figsize=(10, 6))
plt.bar(range(len(amount_analysis)), amount_analysis['Fraud_Rate'],
        tick_label=amount_analysis['Amount_Bin'], color='lightgreen', alpha=0.7)
plt.xlabel('Transaction Amount Bin')
plt.ylabel('Fraud Rate (%)')
plt.title('Fraud Rate by Transaction Amount')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('fraud_by_amount.png', dpi=300, bbox_inches='tight')
plt.show()

# 13. 분석 결과 저장
hour_group_stats.to_csv('hour_group_fraud_rate.csv', index=False)
quantity_group_stats.to_csv('quantity_fraud_rate.csv', index=False)
amount_analysis.to_csv('amount_fraud_rate.csv', index=False)

print("\n" + "="*70)
print("="*70)
print("생성된 추가 파일:")
print("  - dependence_transaction_hour.png")
print("  - dependence_quantity.png")
print("  - dependence_transaction_amount.png")
print("  - fraud_by_hour.png")
print("  - fraud_by_quantity.png")
print("  - fraud_by_amount.png")
print("  - hour_group_fraud_rate.csv")
print("  - quantity_fraud_rate.csv")
print("  - amount_fraud_rate.csv")

import pandas as pd

# 저장된 CSV 읽기
hour_df = pd.read_csv('hour_group_fraud_rate.csv')
quantity_df = pd.read_csv('quantity_fraud_rate.csv')
amount_df = pd.read_csv('amount_fraud_rate.csv')

print("="*70)
print("1. 시간대별 사기율")
print("="*70)
print(hour_df.to_string(index=False))

print("\n" + "="*70)
print("2. 수량별 사기율")
print("="*70)
print(quantity_df.to_string(index=False))

print("\n" + "="*70)
print("3. 금액 구간별 사기율")
print("="*70)
print(amount_df.to_string(index=False))

print("\n" + "="*70)
print("Quantity × Amount 상호작용 분석")
print("="*70)

df_interaction = df.copy()

# Amount 3분위로 나누기
df_interaction['Amount_Group'] = pd.qcut(
    df_interaction['Transaction Amount'], 
    q=3, 
    labels=['Low', 'Medium', 'High'],
    duplicates='drop'
)

# Quantity도 그룹화
df_interaction['Quantity_Group'] = df_interaction['Quantity'].apply(
    lambda x: '3+' if x >= 3 else str(int(x))
)

# 조합별 사기율
interaction_stats = df_interaction.groupby(
    ['Quantity_Group', 'Amount_Group']
)['Is Fraudulent'].agg([
    ('Fraud_Rate', 'mean'),
    ('Count', 'count'),
    ('Fraud_Count', 'sum')
]).reset_index()
interaction_stats['Fraud_Rate'] = interaction_stats['Fraud_Rate'] * 100

print("\nQuantity × Amount 조합별 사기율:")
print(interaction_stats)

# 피벗 테이블로 보기 쉽게
pivot_table = interaction_stats.pivot(
    index='Quantity_Group', 
    columns='Amount_Group', 
    values='Fraud_Rate'
)
print("\n[피벗 테이블]")
print(pivot_table)

# 시각화
plt.figure(figsize=(10, 6))
for amount in ['Low', 'Medium', 'High']:
    data = interaction_stats[interaction_stats['Amount_Group'] == amount]
    plt.plot(data['Quantity_Group'], data['Fraud_Rate'], 
             marker='o', label=f'Amount: {amount}', linewidth=2)

plt.xlabel('Quantity Group')
plt.ylabel('Fraud Rate (%)')
plt.title('Fraud Rate: Quantity × Amount Interaction')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('interaction_quantity_amount.png', dpi=300, bbox_inches='tight')
plt.show()

print("생성된 파일: interaction_quantity_amount.png")

# 3-way 상호작용
df_3way = df.copy()
df_3way['Hour_Group'] = df_3way['Transaction Hour'].apply(
    lambda x: '심야' if 0 <= x < 6 else '낮'
)
df_3way['Quantity_Group'] = df_3way['Quantity'].apply(
    lambda x: '2개' if x == 2 else '기타'
)
df_3way['Amount_Group'] = pd.qcut(
    df_3way['Transaction Amount'], 
    q=3, 
    labels=['Low', 'Medium', 'High'],
    duplicates='drop'
)

three_way = df_3way.groupby(
    ['Hour_Group', 'Quantity_Group', 'Amount_Group']
)['Is Fraudulent'].mean() * 100

print(three_way.unstack(level=[1,2]))

