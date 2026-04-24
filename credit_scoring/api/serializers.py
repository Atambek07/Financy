from rest_framework import serializers
from .models import CreditApplication, ModelVersion, PredictionLog


# ──────────────────────────────────────────────
# CreditApplication
# ──────────────────────────────────────────────

class CreditApplicationSerializer(serializers.ModelSerializer):
    class Meta:
        model = CreditApplication
        fields = "__all__"
        read_only_fields = ("id", "created_at")

    # ── Валидация на уровне полей ────────────────

    def validate_salary(self, value):
        if value <= 0:
            raise serializers.ValidationError("Зарплата должна быть больше 0.")
        return value

    def validate_debts(self, value):
        if value < 0:
            raise serializers.ValidationError("Долги не могут быть отрицательными.")
        return value

    def validate_loan_amount(self, value):
        if value <= 0:
            raise serializers.ValidationError("Сумма кредита должна быть больше 0.")
        return value

    def validate_loan_term(self, value):
        if value <= 0:
            raise serializers.ValidationError("Срок кредита должен быть положительным (в месяцах).")
        return value

    def validate_age(self, value):
        if not (18 <= value <= 120):
            raise serializers.ValidationError("Возраст должен быть от 18 до 120 лет.")
        return value

    def validate_credit_history(self, value):
        if not (0.0 <= value <= 1.0):
            raise serializers.ValidationError("Оценка кредитной истории должна быть от 0 до 1.")
        return value

    def validate_employment_years(self, value):
        if value < 0:
            raise serializers.ValidationError("Стаж работы не может быть отрицательным.")
        return value

    def validate_health_score(self, value):
        if not (0.0 <= value <= 1.0):
            raise serializers.ValidationError("Оценка здоровья должна быть от 0 до 1.")
        return value

    # ── Перекрестная валидация полей ────────────────

    def validate(self, data):
        debt_to_income = data.get("debts", 0) / (data.get("salary", 1))
        if debt_to_income > 20:
            raise serializers.ValidationError(
                {"debts": "Отношение долга к доходу нереалистично высокое (>20x)."}
            )
        return data


# ──────────────────────────────────────────────
# ModelVersion
# ──────────────────────────────────────────────

class ModelVersionSerializer(serializers.ModelSerializer):
    class Meta:
        model = ModelVersion
        fields = "__all__"
        read_only_fields = ("id", "created_at")


class ModelVersionSummarySerializer(serializers.ModelSerializer):
    """Облегченный сериализатор для списковых представлений (list views)."""
    class Meta:
        model = ModelVersion
        fields = ("id", "name", "version", "is_active", "metrics", "threshold", "created_at")
        read_only_fields = fields


# ──────────────────────────────────────────────
# PredictionLog
# ──────────────────────────────────────────────

class PredictionLogSerializer(serializers.ModelSerializer):
    application_detail = CreditApplicationSerializer(source="application", read_only=True)
    model_info = ModelVersionSummarySerializer(source="model_version", read_only=True)

    class Meta:
        model = PredictionLog
        fields = (
            "id",
            "application",
            "application_detail",
            "model_version",
            "model_info",
            "probability",
            "label",
            "from_cache",
            "created_at",
        )
        read_only_fields = fields


# ──────────────────────────────────────────────
# Эндпоинт предсказания (запрос + ответ)
# ──────────────────────────────────────────────

class PredictRequestSerializer(serializers.Serializer):
    """Схема входных данных для POST /api/predict/"""
    salary = serializers.FloatField(min_value=0.01)
    debts = serializers.FloatField(min_value=0)
    loan_amount = serializers.FloatField(min_value=0.01)
    loan_term = serializers.FloatField(min_value=1)
    age = serializers.FloatField(min_value=18, max_value=120)
    credit_history = serializers.FloatField(min_value=0.0, max_value=1.0)
    employment_years = serializers.FloatField(min_value=0)
    health_score = serializers.FloatField(min_value=0.0, max_value=1.0)

    def validate(self, data):
        if data["debts"] / data["salary"] > 20:
            raise serializers.ValidationError("Отношение долга к доходу слишком высокое.")
        return data


class PredictResponseSerializer(serializers.Serializer):
    """Схема выходных данных для POST /api/predict/"""
    probability = serializers.FloatField()
    label = serializers.CharField()
    from_cache = serializers.BooleanField()
    application_id = serializers.IntegerField()
    prediction_id = serializers.IntegerField()
    model_version = serializers.CharField()


# ──────────────────────────────────────────────
# Эндпоинт обучения
# ──────────────────────────────────────────────

class TrainResponseSerializer(serializers.Serializer):
    """Схема ответа для POST /api/train/"""
    model_version_id = serializers.IntegerField()
    version = serializers.CharField()
    metrics = serializers.DictField()
    message = serializers.CharField()