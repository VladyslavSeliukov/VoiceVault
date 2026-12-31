from django.apps import AppConfig


class AnswersConfig(AppConfig):
    """The only app of the site: answers, verdicts of the judge and reviews."""

    name = "answers"
    default_auto_field = "django.db.models.BigAutoField"
