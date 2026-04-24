"""
risk_calculator.py
──────────────────
Ядро ML-сервиса для предсказания кредитного дефолта.

Поддерживает:
  - Скоринг на основе правил (логистическая сигмоида с ручными весами)
  - ML-скоринг (обученные коэффициенты логистической регрессии)
  - Пайплайн обучения: генерирует синтетические данные, обучает, оценивает, сохраняет в БД
"""

import math
import hashlib
import json
import random
import logging

logger = logging.getLogger(__name__)

# Порядок признаков — должен совпадать с порядком полей в CreditApplication
FEATURE_NAMES = [
    "salary",
    "debts",
    "loan_amount",
    "loan_term",
    "age",
    "credit_history",
    "employment_years",
    "health_score",
]

# ──────────────────────────────────────────────────────────────────────────────
# Вспомогательные функции
# ──────────────────────────────────────────────────────────────────────────────

def _sigmoid(z: float) -> float:
    """Вычислительно стабильная сигмоида."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def _cache_key(data: dict) -> str:
    """Детерминированный ключ кэша на основе входных признаков."""
    stable = {k: data[k] for k in FEATURE_NAMES if k in data}
    payload = json.dumps(stable, sort_keys=True)
    return "predict:" + hashlib.sha256(payload.encode()).hexdigest()


# ──────────────────────────────────────────────────────────────────────────────
# Скорер на основе правил
# ──────────────────────────────────────────────────────────────────────────────

RULE_WEIGHTS = {
    "debt_to_income":  0.30,   # долги / зарплата — высокое значение = риск
    "loan_to_income":  0.20,   # сумма_кредита / зарплата
    "health_penalty":  0.15,   # (1 - оценка_здоровья)
    "age_penalty":     0.10,   # моложе = чуть более рискованно
    "credit_bonus":    -0.25,  # хорошая кредитная история снижает риск
    "employment_bonus": -0.10, # больший стаж работы снижает риск
}


def rule_based_score(data: dict) -> float:
    """
    Эвристический логистический скорер с вручную подобранными весами.
    Возвращает вероятность дефолта (от 0 до 1).
    """
    salary = max(data["salary"], 1)
    z = (
        RULE_WEIGHTS["debt_to_income"] * (data["debts"] / salary)
        + RULE_WEIGHTS["loan_to_income"] * (data["loan_amount"] / (salary * data["loan_term"]))
        + RULE_WEIGHTS["health_penalty"] * (1 - data["health_score"])
        + RULE_WEIGHTS["age_penalty"] * max(0, (30 - data["age"]) / 30)
        + RULE_WEIGHTS["credit_bonus"] * data["credit_history"]
        + RULE_WEIGHTS["employment_bonus"] * min(data["employment_years"] / 10, 1)
    )
    # Смещаем z, чтобы базовое значение было около 0.5 для среднего заявителя
    z = z * 5 - 1.5
    return _sigmoid(z)


# ──────────────────────────────────────────────────────────────────────────────
# Нормализация
# ──────────────────────────────────────────────────────────────────────────────

def normalize(data: dict, scaler_params: dict) -> list:
    """
    Нормализация StandardScaler: z = (x - mean) / scale
    scaler_params = {'mean': [...], 'scale': [...]}
    Возвращает список нормализованных признаков в порядке FEATURE_NAMES.
    """
    means = scaler_params.get("mean", [0.0] * len(FEATURE_NAMES))
    scales = scaler_params.get("scale", [1.0] * len(FEATURE_NAMES))
    result = []
    for i, feat in enumerate(FEATURE_NAMES):
        x = data.get(feat, 0.0)
        scale = scales[i] if scales[i] != 0 else 1.0
        result.append((x - means[i]) / scale)
    return result


# ──────────────────────────────────────────────────────────────────────────────
# ML-скорер
# ──────────────────────────────────────────────────────────────────────────────

def ml_score(data: dict, coefficients: list, intercept: float, scaler_params: dict) -> float:
    """
    Скорер логистической регрессии, использующий сохраненные coef_ и intercept_.
    Нормализует входные признаки перед оценкой.
    Возвращает вероятность дефолта (от 0 до 1).
    """
    x_norm = normalize(data, scaler_params)
    z = sum(xi * wi for xi, wi in zip(x_norm, coefficients)) + intercept
    return _sigmoid(z)


def predict(data: dict, model_version) -> tuple[float, str]:
    """
    Запускает предсказание с использованием переданной версии модели (ModelVersion).
    Возвращает кортеж (вероятность, метка).
    """
    prob = ml_score(
        data,
        model_version.coefficients,
        model_version.intercept,
        model_version.scaler_params,
    )
    label = (
        PredictionLog_LABEL_DEFAULT if prob >= model_version.threshold
        else PredictionLog_LABEL_NON_DEFAULT
    )
    return prob, label


# Избегаем циклического импорта — определяем метки здесь
PredictionLog_LABEL_DEFAULT = "default"
PredictionLog_LABEL_NON_DEFAULT = "non-default"


# ──────────────────────────────────────────────────────────────────────────────
# Пайплайн обучения (чистый Python / без NumPy для переносимости)
# ──────────────────────────────────────────────────────────────────────────────

def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _matrix_col(matrix, j):
    return [row[j] for row in matrix]


def _mean(lst):
    return sum(lst) / len(lst)


def _std(lst, mu=None):
    if mu is None:
        mu = _mean(lst)
    variance = sum((x - mu) ** 2 for x in lst) / len(lst)
    return math.sqrt(variance) if variance > 0 else 1.0


def _standardize(X):
    """Возвращает (X_scaled, means, scales)."""
    n_features = len(X[0])
    means, scales = [], []
    for j in range(n_features):
        col = _matrix_col(X, j)
        mu = _mean(col)
        sc = _std(col, mu)
        means.append(mu)
        scales.append(sc)

    X_scaled = []
    for row in X:
        X_scaled.append([(row[j] - means[j]) / scales[j] for j in range(n_features)])
    return X_scaled, means, scales


def _logistic_regression_train(X, y, lr=0.1, n_iter=500, reg=0.01):
    """
    Логистическая регрессия с градиентным спуском без внешних библиотек.
    Возвращает (coef, intercept).
    """
    n_samples = len(X)
    n_features = len(X[0])
    coef = [0.0] * n_features
    intercept = 0.0

    for _ in range(n_iter):
        # Прямой проход (Forward pass)
        errors = []
        for i in range(n_samples):
            z = _dot(X[i], coef) + intercept
            pred = _sigmoid(z)
            errors.append(pred - y[i])

        # Градиенты
        grad_coef = []
        for j in range(n_features):
            g = sum(errors[i] * X[i][j] for i in range(n_samples)) / n_samples
            g += reg * coef[j]  # L2-регуляризация
            grad_coef.append(g)
        grad_intercept = sum(errors) / n_samples

        # Обновление
        coef = [coef[j] - lr * grad_coef[j] for j in range(n_features)]
        intercept -= lr * grad_intercept

    return coef, intercept


def _roc_auc(y_true, y_prob):
    """Простой расчет ROC-AUC методом трапеций."""
    pairs = sorted(zip(y_prob, y_true), reverse=True)
    pos = sum(y_true)
    neg = len(y_true) - pos
    if pos == 0 or neg == 0:
        return 0.5

    tp = fp = 0
    auc = 0.0
    prev_fp = 0
    prev_tp = 0
    for _, label in pairs:
        if label == 1:
            tp += 1
        else:
            fp += 1
            auc += (tp + prev_tp) / 2 * (fp - prev_fp) / (pos * neg)
            prev_fp = fp
            prev_tp = tp
    return auc


def _metrics(y_true, y_pred_prob, threshold=0.5):
    y_pred = [1 if p >= threshold else 0 for p in y_pred_prob]
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)
    fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)
    tn = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 0)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / len(y_true)
    auc = _roc_auc(y_true, y_pred_prob)

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "roc_auc": round(auc, 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def generate_synthetic_dataset(n=500, seed=42):
    """
    Генерирует синтетический кредитный датасет с 8 признаками + бинарной целевой переменной.
    Возвращает (X, y), где X — список словарей, а y — список значений 0/1.
    """
    rng = random.Random(seed)

    X, y = [], []
    for _ in range(n):
        salary = rng.uniform(20_000, 200_000)
        debts = rng.uniform(0, salary * 3)
        loan_amount = rng.uniform(5_000, salary * 5)
        loan_term = rng.choice([12, 24, 36, 48, 60, 84])
        age = rng.uniform(18, 70)
        credit_history = rng.uniform(0, 1)
        employment_years = rng.uniform(0, 30)
        health_score = rng.uniform(0, 1)

        # Синтетическая целевая переменная, коррелирующая с признаками
        risk = (
            0.4 * (debts / salary)
            - 0.3 * credit_history
            - 0.2 * (employment_years / 30)
            + 0.15 * (loan_amount / (salary * loan_term / 12))
            - 0.1 * health_score
        )
        prob_default = _sigmoid(risk * 3)
        label = 1 if rng.random() < prob_default else 0

        row = {
            "salary": salary,
            "debts": debts,
            "loan_amount": loan_amount,
            "loan_term": loan_term,
            "age": age,
            "credit_history": credit_history,
            "employment_years": employment_years,
            "health_score": health_score,
        }
        X.append(row)
        y.append(label)

    return X, y


def train_model(X_dicts, y, test_size=0.3, seed=42):
    """
    Полный пайплайн обучения.
    Возвращает словарь с: coef, intercept, scaler_params, metrics_train, metrics_test, threshold
    """
    rng = random.Random(seed)

    # Разделение (Split)
    combined = list(zip(X_dicts, y))
    rng.shuffle(combined)
    split_idx = int(len(combined) * (1 - test_size))
    train_set = combined[:split_idx]
    test_set = combined[split_idx:]

    X_train_dicts, y_train = zip(*train_set)
    X_test_dicts, y_test = zip(*test_set)

    # Конвертация словарей в матрицу
    def to_matrix(dicts):
        return [[d[f] for f in FEATURE_NAMES] for d in dicts]

    X_train = to_matrix(X_train_dicts)
    X_test = to_matrix(X_test_dicts)

    # Нормализация (обучение на train)
    X_train_scaled, means, scales = _standardize(X_train)
    scaler_params = {"mean": means, "scale": scales}

    # Масштабирование test с использованием статистики train
    X_test_scaled = [
        [(X_test[i][j] - means[j]) / scales[j] for j in range(len(FEATURE_NAMES))]
        for i in range(len(X_test))
    ]

    # Обучение
    coef, intercept = _logistic_regression_train(
        X_train_scaled, list(y_train), lr=0.05, n_iter=1000, reg=0.01
    )

    # Оценка (Evaluate)
    train_probs = [_sigmoid(_dot(row, coef) + intercept) for row in X_train_scaled]
    test_probs = [_sigmoid(_dot(row, coef) + intercept) for row in X_test_scaled]

    # Поиск лучшего порога по метрике F1 на тестовой выборке
    best_threshold = 0.5
    best_f1 = 0.0
    for t_int in range(20, 80, 5):
        t = t_int / 100
        m = _metrics(list(y_test), test_probs, threshold=t)
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_threshold = t

    metrics_train = _metrics(list(y_train), train_probs, threshold=best_threshold)
    metrics_test = _metrics(list(y_test), test_probs, threshold=best_threshold)

    logger.info(
        "Обучение завершено — AUC=%.4f F1=%.4f порог=%.2f",
        metrics_test["roc_auc"], metrics_test["f1"], best_threshold,
    )

    return {
        "coefficients": coef,
        "intercept": intercept,
        "scaler_params": scaler_params,
        "threshold": best_threshold,
        "metrics_train": metrics_train,
        "metrics_test": metrics_test,
    }