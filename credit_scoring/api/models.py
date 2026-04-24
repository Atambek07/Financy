from django.db import models


class CreditApplication(models.Model):
    """Хранит 8 входных признаков для кредитной заявки."""

    # Финансовые признаки
    salary = models.FloatField(help_text="Ежемесячная зарплата")
    debts = models.FloatField(help_text="Общая сумма непогашенных долгов")
    loan_amount = models.FloatField(help_text="Запрашиваемая сумма кредита")
    loan_term = models.FloatField(help_text="Срок кредита в месяцах")

    # Личные/кредитные признаки
    age = models.FloatField(help_text="Возраст заявителя")
    credit_history = models.FloatField(help_text="Оценка кредитной истории (0-1)")
    employment_years = models.FloatField(help_text="Стаж работы (лет)")
    health_score = models.FloatField(help_text="Оценка здоровья (0-1)")

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        verbose_name = "Кредитная заявка"
        verbose_name_plural = "Кредитные заявки"

    def __str__(self):
        return f"Заявка #{self.pk} — зарплата={self.salary}, кредит={self.loan_amount}"


class ModelVersion(models.Model):
    """Отслеживает обученные версии модели."""

    name = models.CharField(max_length=100, help_text="Название модели (например, 'logistic_regression')")
    version = models.CharField(max_length=50, help_text="Семантическая версия (например, '1.0.0')")
    is_active = models.BooleanField(default=False, help_text="Это текущая активная модель?")
    metrics = models.JSONField(default=dict, help_text="Метрики обучения: ROC-AUC, F1 и т.д.")

    # Сохраненные коэффициенты модели (логистическая регрессия)
    coefficients = models.JSONField(default=list, help_text="Коэффициенты модели (coef_)")
    intercept = models.FloatField(default=0.0, help_text="Свободный член (intercept) модели")
    threshold = models.FloatField(default=0.5, help_text="Порог классификации")
    scaler_params = models.JSONField(default=dict, help_text="Среднее/масштаб (mean/scale) для нормализации")

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        verbose_name = "Версия модели"
        verbose_name_plural = "Версии модели"

    def save(self, *args, **kwargs):
        # Гарантирует, что одновременно активна только одна модель
        if self.is_active:
            ModelVersion.objects.filter(is_active=True).exclude(pk=self.pk).update(is_active=False)
        super().save(*args, **kwargs)

    def __str__(self):
        active_label = " [АКТИВНА]" if self.is_active else ""
        return f"{self.name} v{self.version}{active_label}"


class PredictionLog(models.Model):
    """Хранит результаты предсказаний, связанные с заявкой и версией модели."""

    LABEL_DEFAULT = "default"
    LABEL_NON_DEFAULT = "non-default"
    LABEL_CHOICES = [
        (LABEL_DEFAULT, "Дефолт"),
        (LABEL_NON_DEFAULT, "Без дефолта"),
    ]

    application = models.ForeignKey(
        CreditApplication,
        on_delete=models.CASCADE,
        related_name="predictions",
    )
    model_version = models.ForeignKey(
        ModelVersion,
        on_delete=models.SET_NULL,
        null=True,
        related_name="predictions",
    )
    probability = models.FloatField(help_text="Предсказанная вероятность дефолта (0-1)")
    label = models.CharField(max_length=20, choices=LABEL_CHOICES)
    from_cache = models.BooleanField(default=False, help_text="Был ли этот результат получен из кэша?")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        verbose_name = "Журнал предсказаний"
        verbose_name_plural = "Журналы предсказаний"

    def __str__(self):
        return f"Предсказание #{self.pk} — {self.get_label_display()} ({self.probability:.2%})"