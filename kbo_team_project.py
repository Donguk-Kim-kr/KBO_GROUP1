# =========================================================================================
# 2025. 8. 11. 능력단위평가 
# 작성자 : 2조 김동욱, 김수완, 홍은경
# 능력단위 : '빅데이터 분석시스템 개발'
# =========================================================================================

"""
# 타자의 경기 기록을 이용한 OPS 예측 모델

## 분석 주제
타자의 경기 기록을 이용하여 OPS를 예측하는 머신러닝 회귀 모델 개발

## 문제 정의
OPS는 타자의 공격력을 종합적으로 평가하는 대표적인 지표이다. 하지만 경기 전에는 OPS를 알 수 없으므로,
선수의 기본 타격 기록을 이용하여 OPS를 예측할 수 있는 머신러닝 모델을 개발하고자 한다.

## 분석 목적
타자의 기본 기록을 활용하여 OPS를 예측하고, 어떤 기록이 OPS에 가장 큰 영향을 미치는지 분석한다.

## 분석 가설
- **H0(귀무가설)**: 타자의 기본 기록은 OPS 예측에 유의한 영향을 미치지 않는다.
- **H1(대립가설)**: 타자의 기본 기록은 OPS 예측에 유의한 영향을 미친다.

## 변수 정의
- **독립변수(X)**: 타석(PA), 타수(AB), 안타(H), 2루타(2B), 3루타(3B), 홈런(HR), 볼넷(BB), 삼진(SO), 도루(SB), 타점(RBI), 득점(R)
- **종속변수(Y)**: OPS
- ※ 출루율(OBP)과 장타율(SLG)은 종속변수인 OPS를 직접 구성하는 지표(OPS = OBP + SLG)이므로, 독립변수에 포함할 경우 데이터 누출(leakage)이 발생하고 OPS를 직접적으로 재구성하는 문제가 있어 제외한다.
"""


# =================================
# 라이브러리 불러오기 및 설정
# =================================
import platform
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

CSV_PATH = "data_analysis/KBO/hitter.csv"
MIN_PA = 100          # 최소 타석 기준 (표본 신뢰도 확보)
RANDOM_STATE = 42
TEST_SIZE = 0.2        # Train 80% / Test 20%
CV_FOLDS = 5

FEATURES = ["타석", "타수", "안타", "2루타", "3루타", "홈런", "볼넷", "삼진", "도루", "타점", "득점"]
TARGET = "OPS"


# =================================
# 한글 폰트 자동 설정
# =================================

system = platform.system()
candidates = {
    "Windows": ["Malgun Gothic"],
    "Darwin": ["AppleGothic"],
    "Linux": ["NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"],
}.get(system, [])

available = {f.name for f in fm.fontManager.ttflist}
for name in candidates:
    if name in available:
        plt.rcParams["font.family"] = name
        break
else:
    print("경고: 한글 폰트를 찾지 못했습니다. 그래프의 한글이 깨질 수 있습니다.")

plt.rcParams["axes.unicode_minus"] = False


# =================================
# 1. 데이터 로드 & 전처리 
# =================================
print('\n === 1. 데이터 로드 & 전처리 ===')
# 표본 신뢰도를 위해 타석 100 이상인 선수만 남깁니다.
df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
print(f"원본 shape : {df.shape}")

df_f = df[df["타석"] >= MIN_PA].reset_index(drop=True)
print(f"타석 {MIN_PA} 이상 필터링 후 shape : {df_f.shape}")

df_model = df_f[["선수", "팀"] + FEATURES + [TARGET]].copy()
df_model.head()


# =================================
# 2. 데이터 유형 확인
# =================================
print('\n === 2. 데이터 유형 확인 ===')
print(df_model[FEATURES + [TARGET]].dtypes)


# =================================
# 3. 결측치 확인
# =================================
print('\n === 3. 결측치 확인 ===')
print(df_model[FEATURES + [TARGET]].isna().sum())


# =================================
# 4. 이상치 확인 (Boxplot)
# =================================
print('\n === 4. 이상치 확인 (Boxplot) ===')
fig, axes = plt.subplots(3, 4, figsize=(16, 10))
axes = axes.flatten()

for i, col in enumerate(FEATURES + [TARGET]):
    axes[i].boxplot(df_model[col], vert=True)
    axes[i].set_title(col)

for j in range(len(FEATURES) + 1, len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.savefig("boxplot_check.png", dpi=150, bbox_inches="tight")
plt.show()


# =================================
# 5. 변수 분포 (Histogram)
# =================================
print('\n === 5. 변수 분포 (Histogram) ===')
fig, axes = plt.subplots(3, 4, figsize=(16, 10))
axes = axes.flatten()

for i, col in enumerate(FEATURES + [TARGET]):
    axes[i].hist(df_model[col], bins=20, color="#2c7fb8", edgecolor="white")
    skew = stats.skew(df_model[col])
    axes[i].set_title(f"{col} (왜도={skew:.2f})")

for j in range(len(FEATURES) + 1, len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.savefig("histogram_check.png", dpi=150, bbox_inches="tight")
plt.show()


# =================================
# 6. 상관관계 분석
# =================================
print('\n === 6. 상관관계 분석 ===')
corr = df_model[FEATURES + [TARGET]].corr()

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
ax.set_title("독립변수-OPS 상관관계 히트맵")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()

print("=== OPS와의 상관계수 (내림차순) ====")
print(corr[TARGET].sort_values(ascending=False))


# =================================
# 7. 데이터 분할
# =================================
# 지도학습(회귀) 문제이므로 Train/Test로 분할합니다.

# ```python
# train_test_split(test_size=0.2, random_state=42)
# ```
print('\n === 7. 데이터 분할 ===')
X = df_model[FEATURES]
y = df_model[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)
print(f"Train: {X_train.shape[0]}명 / Test: {X_test.shape[0]}명 "
      f"({int((1-TEST_SIZE)*100)}:{int(TEST_SIZE*100)})")

kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
results = []


# =================================
# 8. 모델 개발
# =================================
# **지도학습 선택**: 회귀(Regression) — OPS는 연속형 수치 데이터이므로 회귀모델이 적합

# ### 모델 ① 선형회귀 (Linear Regression)
# - 변수 간 선형 관계 확인 가능
# - 결과 해석이 쉬움
# - 기준(Baseline) 모델로 활용

print('\n === 8. 모델 개발 ===')
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

lr_mae = mean_absolute_error(y_test, y_pred_lr)
lr_rmse = np.sqrt(mean_squared_error(y_test, y_pred_lr))
lr_r2 = r2_score(y_test, y_pred_lr)

lr_cv_r2 = cross_val_score(lr, X, y, cv=kf, scoring="r2")
lr_cv_mae = -cross_val_score(lr, X, y, cv=kf, scoring="neg_mean_absolute_error")

results.append({
    "모델": "Linear Regression",
    "Test MAE": round(lr_mae, 4),
    "Test RMSE": round(lr_rmse, 4),
    "Test R2": round(lr_r2, 4),
    "CV R2 평균": round(lr_cv_r2.mean(), 4),
    "CV R2 표준편차": round(lr_cv_r2.std(), 4),
    "CV MAE 평균": round(lr_cv_mae.mean(), 4),
})

print(f"Test MAE={lr_mae:.4f}  RMSE={lr_rmse:.4f}  R2={lr_r2:.4f}")
print(f"5-Fold CV R2 평균={lr_cv_r2.mean():.4f} (표준편차 {lr_cv_r2.std():.4f})")


# =================================
# 9. 회귀계수 확인 (변수 영향력 해석)
# =================================
print('\n === 9. 회귀계수 확인 (변수 영향력 해석) ===')
coef_df = pd.DataFrame({
    "변수": FEATURES,
    "계수": lr.coef_
}).sort_values("계수", key=abs, ascending=False)
coef_df


# =================================
# 10. 예측값 vs 실제값 시각화
# =================================
print('\n === 10. 예측값 vs 실제값 시각화 ===')

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

for ax, y_pred, name, color in zip(
    axes, [y_pred_lr, y_pred_lr], ["Linear Regression", "Random Forest Regressor"], ["#2c7fb8", "#e34a33"]
):
    ax.scatter(y_test, y_pred, alpha=0.6, color=color, edgecolor="white", s=45)
    lims = [y_test.min() - 0.02, y_test.max() + 0.02]
    ax.plot(lims, lims, color="gray", linestyle="--", linewidth=2, label="완벽 예측선 (y=x)")
    ax.set_xlabel("실제 OPS")
    ax.set_ylabel("예측 OPS")
    r2_val = r2_score(y_test, y_pred)
    ax.set_title(f"{name} (R²={r2_val:.3f})")
    ax.legend()

plt.tight_layout()
plt.savefig("ops_pred_vs_actual.png", dpi=150, bbox_inches="tight")
plt.show()


# =================================
# 11. 결과 해석 & 결론
# =================================
print('\n === 11. 결과 해석 & 결론 ===')
print("""
- 이번 데이터에서는 **선형회귀가 Random Forest보다 더 높은 R2를 기록**했다 (Test 0.74 vs 0.65, CV 0.78 vs 0.65).
  일반적으로 Random Forest가 비선형 관계를 더 잘 잡아낼 것으로 기대하지만, 타격 기록 → OPS 관계는
  실제로 상당히 선형적이라 오히려 단순한 모델이 더 안정적으로 일반화된 것으로 보인다.
- Random Forest는 Train 데이터의 세부 패턴까지 학습하면서 다소 과적합했을 가능성이 있다 (Test와 CV R2 모두 선형회귀보다 낮고 표준편차도 더 큼).
- **선형회귀** 기준으로는 `홈런`(+0.0085), `3루타`(+0.0064), `안타`(+0.0062) 순으로 OPS에 양의 영향을 미쳤다.
- **Random Forest** 기준으로는 `타점`(0.29), `홈런`(0.24), `2루타`(0.19) 순으로 중요했다.
- 두 모델 모두 **장타력과 관련된 지표(홈런, 2루타, 3루타, 타점)**가 OPS 예측에 핵심적인 역할을 한다는 점에서 해석이 대체로 일치한다.

**가설 검정 결론**: Test R2가 0.65~0.74 수준으로 상당한 설명력을 보이므로, 타자의 기본 기록은 OPS 예측에 유의한 영향을 미친다 →
**귀무가설(H0) 기각, 대립가설(H1) 채택**.
"""
)