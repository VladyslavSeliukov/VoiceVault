# Django and DRF Next to FastAPI and SQLAlchemy

VoiceVault uses FastAPI, SQLAlchemy and Alembic. This site uses Django, because it needs a
login, forms, lists and rights, and Django brings all of them. The examples are from this
repository.

## Django and SQLAlchemy

| | Django | SQLAlchemy in the bot |
|---|---|---|
| **Pattern** | Active Record: a row saves itself, `review.save()` | Data Mapper with a Unit of Work: a session collects changes and writes them on `commit()` |
| **Transactions** | every query commits at once, unless it is inside `atomic()`. Here `ATOMIC_REQUESTS` wraps each request | a session is always in a transaction |
| **Queries** | `Review.objects.filter(reviewer=user)`, joins with `answer__verdict` | `select(NoteIndex).where(...)`, close to SQL |
| **Lazy loading** | allowed everywhere, so N+1 happens silently | async sessions raise an error instead |
| **Migrations** | `makemigrations` compares the models with earlier migrations, no database needed | Alembic compares the models with a live database |
| **Async** | possible, but the admin, DRF and transactions are synchronous | async from the driver up |

**N+1.** A list of 20 reviews that asks for each verdict on its own takes 20 more queries.
`select_related` joins single rows (`answer__verdict`), `prefetch_related` loads many rows with
one more query (`missing_facts`). SQLAlchemy calls them `joinedload` and `selectinload`. See
`with_verdicts()` in `answers/agreement.py`; two tests check that a longer list takes no more
queries.

## DRF and FastAPI

| | DRF | FastAPI in `src/api` |
|---|---|---|
| **Data** | a serializer checks the input, builds the output and can save the model | a Pydantic model only describes data; saving is up to the route |
| **Types** | fields are declared in `Meta`, type checkers see little of them | annotations are the declaration |
| **Routes** | a `ViewSet` holds the actions on one thing, a router makes the addresses | one function for one route |
| **Rights** | `permission_classes`, one default for the whole API | dependencies, `Depends(...)`, on routes or routers |
| **Lists** | pages and filters are built in | written by hand |
| **Documentation** | a browsable API; OpenAPI needs another library | OpenAPI and `/docs` are built in |
| **Streaming** | awkward with synchronous workers: an open stream blocks one | natural, the answers of the agent are streamed |

**Authentication and authorization** are two steps in DRF. An authentication class finds out who
asks and sets `request.user`. A permission class decides whether that person may. A view that
checks only the first one is open to every account: `admin_view()` has exactly this trap, see
`_require_reviewer()` in `answers/admin.py`.

**Rights on rows** are a third step nobody does for you. `ReviewViewSet` leaves out the reviews of
others in `get_queryset()`, so a foreign id is a 404 in the list and on its own page.

## When to Take Which

- **Django**: accounts, rights, forms, an admin for staff, mostly plain work with tables.
- **FastAPI**: many requests that wait for something, streaming, a small service with an exact
  contract.
