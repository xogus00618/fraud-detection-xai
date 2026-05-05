# XAI Projects

## 1. Fraud Detection with XAI

Kaggle의 합성 전자상거래 데이터를 활용하여 Logistic Regression과 LightGBM의 사기 탐지 성능 및 변수 중요도(Feature Importance)를 SHAP 관점에서 비교 분석한 연구입니다.

### 데이터
- 출처: Kaggle Fraudulent E-Commerce Transactions (합성 데이터)
- 규모: 23,634건 (사기 5%, 정상 95%)
- 주요 변수: 거래 금액, 구매 수량, 고객 나이, 계정 생성일, 거래 시간, 결제 수단 등 17개 피처

### 방법
- 전처리: 이상치 제거, One-Hot Encoding, StandardScaler 적용(로지스틱 한정)
- Logistic Regression: 계수 기반 변수 영향력 분석
- LightGBM: 비선형 패턴 학습 및 SHAP 기반 블랙박스 해석
- 평가: F2-score, ROC-AUC, SHAP Summary/Dependence Plot

### 주요 결과
| 모델 | AUC | F2-score |
|---|---|---|
| LightGBM | 0.8055 | 0.4260 |
| Logistic | 0.7723 | 0.1478 |

- 로지스틱: 거래 금액(Amount) 1위 (선형 관계)
- LightGBM: 거래 시간(Hour) 1위 (심야 사기율 11% — 낮 시간 대비 3.7배)
- 심야+고액+특정수량 조합 시 사기율 최대 7.4배

### 사용 라이브러리
`pandas` `numpy` `scikit-learn` `lightgbm` `shap` `matplotlib` `seaborn`

---

## 2. AI Fairness Audit — Census Income

고소득 예측 모델의 성별 편향을 SHAP으로 시각화하고, 재가중치(Reweighing) 기법으로 공정성을 개선한 연구입니다.

### 데이터
- Census Income (1994년 미국 인구 조사, 8:2 분할)
- 도구: LightGBM, SHAP

### 주요 결과
| 모델 | AUC | DPD | 비고 |
|---|---|---|---|
| 기본 LGBM | 0.8790 | 0.1881 | 성별 차별 존재 |
| 성별 제거 | 0.8782 | 0.1813 | Proxy로 편향 지속 |
| 재가중치 | 0.8729 | 0.1052 | 공정성 44% 개선 |

### 핵심 발견
- 구조적 차별: 여성 SHAP 값 전체 음수, 남성 전체 양수
- Proxy Bias: 성별 제거 후 Relationship 변수가 대리 변수로 작동
- Unawareness 한계 입증: 단순 변수 제거로 편향 제거 불가

### 결론
재가중치 기법 적용으로 정확도 손실 1% 미만, 공정성 44% 개선 달성

### 사용 라이브러리
`lightgbm` `shap` `pandas` `numpy` `scikit-learn`
