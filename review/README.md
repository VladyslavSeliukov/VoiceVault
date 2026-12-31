# Is the Judge Right?

The eval of VoiceVault lets a model, the judge, decide whether an answer is good. Nobody has
checked the judge. On this site a person reviews the same answers without seeing its
verdict, and the site counts how often the two agree.

## How It Works

1. `import_results` loads the judged answers from `eval/results`. Repeating it adds only new
   ones.
2. The site shows one answer: the question, the dialog, the notes the model saw and the facts
   the answer has to state.
3. The reviewer marks the facts that are not stated and says whether something is made up.
4. Only then the page shows what the judge said and which model wrote the answer. A review
   cannot be changed any more.
5. `Results` shows the agreement and lists the answers the two disagree on.

**No choice of answers.** The site gives one answer at a time, and reloading does not replace
it. Otherwise everyone would skip the long ones.

**More rejected answers than there are.** The judge accepts 3 answers of 4. Someone who
always says "all good" would agree with it often and prove nothing. So a coin decides whether
the next answer is an accepted or a rejected one, and the results show both halves apart.

**The last column of the results** is the agreement to expect on all answers: each half counts
by its real size. A plain average of the reviews would count the rejected ones too much.

**Not fully blind.** The names of the system and the model are hidden, but a reader who knows
the project can guess the system from the form of its notes.

## Running

```bash
echo "REVIEW_SECRET_KEY=$(openssl rand -hex 32)" >> .env

# Once: a database of its own in the Postgres of the bot
docker compose up -d postgres
docker compose exec postgres sh -c 'createdb -U "$POSTGRES_USER" voicevault_review'

docker compose --profile review build review
docker compose --profile review run --rm review python manage.py migrate
docker compose --profile review run --rm review python manage.py import_results
docker compose --profile review run --rm review python manage.py createsuperuser

docker compose --profile review up -d review
```

The site is at `http://localhost:8001`. It is published only on this machine and has no HTTPS,
so it is not meant for a network. Another reviewer needs an account with "Staff status" and
the permission "Can add review".

## API

The same work without the pages, with the login of the site:

| Address | What it does |
|---|---|
| `GET /api/answers/next/` | the answer to review, without the verdict; 204 if none is left |
| `POST /api/reviews/` | saves a review and answers with the verdict |
| `GET /api/reviews/?invented=yes` | own reviews, 20 on a page |
| `GET /api/results/` | the agreement |

## Development

```bash
cd review
uv run pytest          # needs Docker for a throwaway Postgres
uv run mypy . && uv run ruff check .
```

It is a project of its own: the bot neither imports it nor gets its libraries. What Django does
differently from the rest of VoiceVault is in [NOTES.md](NOTES.md).
