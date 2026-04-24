"""
views.py — Представления API для кредитного скоринга
"""
import logging

from django.core.cache import cache
from django.db import transaction
from drf_spectacular.utils import extend_schema, extend_schema_view, OpenApiResponse
from rest_framework import viewsets, status, filters
from rest_framework.decorators import action
from rest_framework.response import Response
from rest_framework.views import APIView

from .models import CreditApplication, ModelVersion, PredictionLog
from .serializers import (
    CreditApplicationSerializer,
    ModelVersionSerializer,
    ModelVersionSummarySerializer,
    PredictionLogSerializer,
    PredictRequestSerializer,
    PredictResponseSerializer,
    TrainResponseSerializer,
)
from .services.risk_calculator import (
    _cache_key,
    predict,
    generate_synthetic_dataset,
    train_model,
    PredictionLog_LABEL_DEFAULT,
    PredictionLog_LABEL_NON_DEFAULT,
)

logger = logging.getLogger(__name__)

CACHE_TTL = 600  # 10 минут


# ──────────────────────────────────────────────────────────────────────────────
# ViewSet для CreditApplication
# ──────────────────────────────────────────────────────────────────────────────

@extend_schema_view(
    list=extend_schema(summary="Получить список всех кредитных заявок"),
    create=extend_schema(summary="Отправить новую кредитную заявку"),
    retrieve=extend_schema(summary="Получить детали заявки"),
    destroy=extend_schema(summary="Удалить кредитную заявку"),
)
class CreditApplicationViewSet(viewsets.ModelViewSet):
    queryset = CreditApplication.objects.prefetch_related("predictions").all()
    serializer_class = CreditApplicationSerializer
    http_method_names = ["get", "post", "delete", "head", "options"]
    filter_backends = [filters.OrderingFilter]
    ordering_fields = ["created_at"]
    ordering = ["-created_at"]

    @extend_schema(summary="Получить предсказания для этой заявки")
    @action(detail=True, methods=["get"])
    def predictions(self, request, pk=None):
        """Возвращает все журналы предсказаний для конкретной заявки."""
        app = self.get_object()
        preds = PredictionLog.objects.filter(application=app)
        serializer = PredictionLogSerializer(preds, many=True)
        return Response(serializer.data)


# ──────────────────────────────────────────────────────────────────────────────
# ViewSet для ModelVersion
# ──────────────────────────────────────────────────────────────────────────────

@extend_schema_view(
    list=extend_schema(summary="Получить список всех версий модели"),
    retrieve=extend_schema(summary="Получить детали версии модели"),
)
class ModelVersionViewSet(viewsets.ReadOnlyModelViewSet):
    queryset = ModelVersion.objects.all()

    def get_serializer_class(self):
        if self.action == "list":
            return ModelVersionSummarySerializer
        return ModelVersionSerializer

    @extend_schema(
        summary="Сделать эту версию модели активной",
        responses={200: ModelVersionSummarySerializer},
    )
    @action(detail=True, methods=["post"])
    def activate(self, request, pk=None):
        """Отмечает версию модели как активную для предсказаний и очищает кэш."""
        model_ver = self.get_object()
        model_ver.is_active = True
        model_ver.save()
        cache.delete_pattern("predict:*")  # инвалидировать (очистить) весь кэш предсказаний
        logger.info("Активирована версия модели %s, кэш очищен.", model_ver)
        return Response(ModelVersionSummarySerializer(model_ver).data)


# ──────────────────────────────────────────────────────────────────────────────
# ViewSet для PredictionLog
# ──────────────────────────────────────────────────────────────────────────────

@extend_schema_view(
    list=extend_schema(summary="Получить список всех журналов предсказаний"),
    retrieve=extend_schema(summary="Получить запись журнала предсказаний"),
)
class PredictionLogViewSet(viewsets.ReadOnlyModelViewSet):
    queryset = PredictionLog.objects.select_related("application", "model_version").all()
    serializer_class = PredictionLogSerializer
    filter_backends = [filters.OrderingFilter]
    ordering_fields = ["created_at", "probability"]
    ordering = ["-created_at"]


# ──────────────────────────────────────────────────────────────────────────────
# Представление предсказания  —  POST /api/predict/
# ──────────────────────────────────────────────────────────────────────────────

class PredictView(APIView):
    @extend_schema(
        summary="Предсказать вероятность кредитного дефолта",
        request=PredictRequestSerializer,
        responses={
            200: PredictResponseSerializer,
            400: OpenApiResponse(description="Ошибка валидации"),
            503: OpenApiResponse(description="Нет доступной активной модели"),
        },
        tags=["predict"],
    )
    def post(self, request):
        # 1. Валидация входных данных
        input_serializer = PredictRequestSerializer(data=request.data)
        input_serializer.is_valid(raise_exception=True)
        input_data = input_serializer.validated_data

        # 2. Получение активной модели
        try:
            active_model = ModelVersion.objects.get(is_active=True)
        except ModelVersion.DoesNotExist:
            return Response(
                {"error": "Активная модель не найдена. Сначала обучите модель через POST /api/train/"},
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )

        # 3. Проверка кэша
        cache_key = _cache_key(input_data)
        cached = cache.get(cache_key)
        from_cache = False

        if cached:
            probability, label = cached["probability"], cached["label"]
            from_cache = True
            logger.debug("Попадание в кэш (HIT) для ключа %s", cache_key[:16])
        else:
            # 4. Запуск ML предсказания
            probability, label = predict(input_data, active_model)
            cache.set(cache_key, {"probability": probability, "label": label}, timeout=CACHE_TTL)
            logger.debug("Промах кэша (MISS) — вычисленная вероятность=%.4f", probability)

        # 5. Сохранение в базу данных
        with transaction.atomic():
            app = CreditApplication.objects.create(**input_data)
            prediction_log = PredictionLog.objects.create(
                application=app,
                model_version=active_model,
                probability=probability,
                label=label,
                from_cache=from_cache,
            )

        # 6. Возврат ответа
        response_data = {
            "probability": round(probability, 6),
            "label": label,
            "from_cache": from_cache,
            "application_id": app.pk,
            "prediction_id": prediction_log.pk,
            "model_version": f"{active_model.name} v{active_model.version}",
        }
        return Response(response_data, status=status.HTTP_200_OK)


# ──────────────────────────────────────────────────────────────────────────────
# Представление обучения  —  POST /api/train/
# ──────────────────────────────────────────────────────────────────────────────

class TrainView(APIView):
    @extend_schema(
        summary="Обучить новую модель логистической регрессии",
        description=(
            "Генерирует синтетический набор данных (500 строк), обучает модель логистической регрессии, "
            "сохраняет ее как новую версию (ModelVersion), делает активной и очищает кэш предсказаний."
        ),
        responses={201: TrainResponseSerializer},
        tags=["train"],
    )
    def post(self, request):
        # 1. Генерация (или использование загруженного) набора данных
        X, y = generate_synthetic_dataset(n=500)

        # 2. Обучение
        result = train_model(X, y)

        # 3. Определение следующей семантической версии
        last = ModelVersion.objects.order_by("-created_at").first()
        if last:
            try:
                major, minor, patch = last.version.split(".")
                next_version = f"{major}.{minor}.{int(patch) + 1}"
            except (ValueError, AttributeError):
                next_version = "1.0.0"
        else:
            next_version = "1.0.0"

        # 4. Сохранение ModelVersion
        model_ver = ModelVersion.objects.create(
            name="logistic_regression",
            version=next_version,
            is_active=True,
            coefficients=result["coefficients"],
            intercept=result["intercept"],
            threshold=result["threshold"],
            scaler_params=result["scaler_params"],
            metrics={
                "train": result["metrics_train"],
                "test": result["metrics_test"],
            },
        )

        # 5. Инвалидация кэша предсказаний
        try:
            cache.delete_pattern("predict:*")
        except AttributeError:
            cache.clear()  # запасной вариант для кэшей, отличных от Redis

        logger.info(
            "Обучена новая модель: %s — AUC=%.4f",
            model_ver,
            result["metrics_test"]["roc_auc"],
        )

        response_data = {
            "model_version_id": model_ver.pk,
            "version": next_version,
            "metrics": result["metrics_test"],
            "message": (
                f"Модель '{model_ver.name}' v{next_version} обучена и активирована. "
                f"Тестовый ROC-AUC: {result['metrics_test']['roc_auc']:.4f}"
            ),
        }
        return Response(response_data, status=status.HTTP_201_CREATED)


# ──────────────────────────────────────────────────────────────────────────────
# Проверка работоспособности (Health check)
# ──────────────────────────────────────────────────────────────────────────────

class HealthView(APIView):
    @extend_schema(summary="Проверка состояния системы (Health check)", tags=["system"])
    def get(self, request):
        active = ModelVersion.objects.filter(is_active=True).first()
        return Response({
            "status": "ok",
            "active_model": str(active) if active else None,
            "cache_backend": cache.__class__.__name__,
        })