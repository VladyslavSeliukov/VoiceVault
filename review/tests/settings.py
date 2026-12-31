"""The settings of the site with values the tests need; the database is replaced."""

import os

os.environ |= {
    "REVIEW_SECRET_KEY": "only-for-tests",
    "POSTGRES_USER": "test",
    "POSTGRES_PASSWORD": "test",
}

from config.settings import *  # noqa: E402, F403

# The real one is slow on purpose, and every test creates users.
PASSWORD_HASHERS = ["django.contrib.auth.hashers.MD5PasswordHasher"]
