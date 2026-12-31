from typing import TYPE_CHECKING

from rest_framework.permissions import BasePermission
from rest_framework.request import Request

from answers.models import REVIEW_PERMISSION

if TYPE_CHECKING:
    # rest_framework.views reads this module from the settings while it is imported.
    from rest_framework.views import APIView


class IsReviewer(BasePermission):
    """Lets in only people who may review answers."""

    def has_permission(self, request: Request, view: "APIView") -> bool:
        """Check the right of the person who asks.

        Args:
            request: The request.
            view: The view it is for.

        Returns:
            Whether the person may use the API.
        """
        return request.user.has_perm(REVIEW_PERMISSION)
