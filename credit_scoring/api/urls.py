from django.urls import path, include
from rest_framework.routers import DefaultRouter

from .views import (
    CreditApplicationViewSet,
    ModelVersionViewSet,
    PredictionLogViewSet,
    PredictView,
    TrainView,
    HealthView,
)

# Создаем роутер и регистрируем наши ViewSet'ы
router = DefaultRouter()
router.register(r"applications", CreditApplicationViewSet, basename="application")
router.register(r"model-versions", ModelVersionViewSet, basename="modelversion")
router.register(r"predictions", PredictionLogViewSet, basename="prediction")

# Определяем URL-шаблоны (маршруты) приложения
urlpatterns = [
    path("", include(router.urls)),
    path("predict/", PredictView.as_view(), name="predict"),
    path("train/", TrainView.as_view(), name="train"),
    path("health/", HealthView.as_view(), name="health"),
]