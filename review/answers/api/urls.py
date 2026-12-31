from django.urls import path
from rest_framework.routers import DefaultRouter

from answers.api.views import AnswerViewSet, ResultsView, ReviewViewSet

router = DefaultRouter()
router.register("answers", AnswerViewSet, basename="answer")
router.register("reviews", ReviewViewSet, basename="review")

urlpatterns = [
    *router.urls,
    path("results/", ResultsView.as_view(), name="results"),
]
