from django.contrib import admin
from .models import CreditApplication, ModelVersion, PredictionLog


@admin.register(CreditApplication)
class CreditApplicationAdmin(admin.ModelAdmin):
    list_display = ("id", "salary", "debts", "loan_amount", "age", "created_at")
    list_filter = ("created_at",)
    ordering = ("-created_at",)
    readonly_fields = ("created_at",)


@admin.register(ModelVersion)
class ModelVersionAdmin(admin.ModelAdmin):
    list_display = ("id", "name", "version", "is_active", "threshold", "created_at")
    list_filter = ("is_active", "name")
    ordering = ("-created_at",)
    readonly_fields = ("created_at",)
    actions = ["set_active"]

    @admin.action(description="Сделать выбранную модель активной")
    def set_active(self, request, queryset):
        if queryset.count() != 1:
            self.message_user(request, "Выберите ровно одну модель для активации.", level="error")
            return
        model_ver = queryset.first()
        model_ver.is_active = True
        model_ver.save()
        self.message_user(request, f"Активирована модель: {model_ver}")


@admin.register(PredictionLog)
class PredictionLogAdmin(admin.ModelAdmin):
    list_display = ("id", "application_id", "label", "probability", "from_cache", "created_at")
    list_filter = ("label", "from_cache", "model_version")
    ordering = ("-created_at",)
    readonly_fields = ("created_at",)
    raw_id_fields = ("application", "model_version")