# Evaluation

Measures how well VoiceVault finds notes, using questions with known answers. The bot's own code does the indexing and the search, so a change in either shows up in the numbers.

Everything here is synthetic: the notes, the questions and the people in them.

## Data

- **`vault/`**: 50 processed notes with their raw transcripts, in the format the bot writes. Some are similar on purpose, such as two outages or two car services.
- **`dataset.yaml`**: 40 questions with the expected notes, facts, tool and, where the question implies them, filters.

The retrieval eval uses the 34 questions that need a search:

| Questions | Count | Expected result |
|---|---|---|
| Answer is in a processed note | 20 | The note is found |
| Answer is only in the raw transcript | 8 | The note made from it is found |
| No answer in the notes | 6 | Nothing is found |

The other six are left out: three are about tags and need no search, and three name a file, which would make the search look better than it is.

## Running

Requirements:

- a filled `.env`
- a running Docker daemon, for a throwaway Postgres container
- Qdrant: `docker compose up -d qdrant`
- Ollama with the model from `EMBEDDING_MODEL`

```bash
uv run pytest eval -m eval
```

The first run also indexes the notes, which adds up to a minute. Later runs reuse the vectors until the notes, the embedding settings or the indexing code change. Notes go to a separate collection, `eval_notes`; the main collection and database are not touched.

Each run prints a table and writes `results/<date>_retrieval.json` with the metrics, the settings, the commit and the notes found for every question. A second run on the same day replaces the file. Low metrics do not fail the run, only a broken search does. The suite is not part of CI.

## Metrics

- **hit@k**: share of questions with an expected note among the first k results. It does not show the place inside k.
- **MRR** (mean reciprocal rank): average of 1 / place of the first expected note, 0 if it was not found. It does not show whether a low value comes from many second places or a few complete misses.
- **empty**: for how many of the unanswerable questions nothing was found.

If a question expects two notes, finding one of them counts as a hit. The place of each is in the results file.

## Baseline

`qwen3-embedding:0.6b`, 5 results per question, commit `4069b06` ([results](results/2026-12-24_retrieval.json)).

| Variant | Questions | hit@1 | hit@3 | hit@5 | MRR | empty |
|---|---|---|---|---|---|---|
| No threshold (the agent's search) | 28 | 68% | 96% | 100% | 0.83 | 0/6 |
| Threshold 0.3 | 28 | 68% | 96% | 100% | 0.83 | 1/6 |
| Threshold 0.5 | 28 | 54% | 75% | 75% | 0.64 | 5/6 |
| Threshold 0.7 | 28 | 7% | 7% | 7% | 0.07 | 6/6 |
| Questions with filters, not applied | 9 | 56% | 89% | 100% | 0.74 | - |
| Questions with filters, applied | 9 | 100% | 100% | 100% | 1.00 | - |

An expected note is always among the first five, so hit@5 cannot show an improvement. hit@1 and MRR can.

## Findings

### The score threshold was dropping answers

`/rag` used a threshold of 0.5. It removed every expected note in 7 of 28 questions, so the user would get "nothing found" or an answer based on other notes, with no error in the log.

The default is now 0.3, which removes none of them. `/rag` still misses one, because it takes only three notes and the expected one is fifth. The price is that it filters little: only one of the six unanswerable questions comes back empty. A lost note cannot be recovered, while an irrelevant one still meets the prompt, which tells the model to answer only from the notes.

No threshold solves this completely. "What did I give Claire for her birthday?" has no answer, but the note about her Mother's Day gift scores 0.66, higher than most correct notes.

The agent's search has no threshold. It grades the found notes with a model instead.

### Filters fix questions about dates

The vectors capture the topic much better than the date. Without filters, the April outage comes before the July one when the question is about July. With the right filter, all nine questions have an expected note in first place.

This is the best case. The filters come from the dataset, not from the agent, and they leave only 1 to 7 notes to choose from.

### The five worst questions

No question missed completely. In these the expected note lost to another one by the widest margin:

| Question | Place | First result | Why |
|---|---|---|---|
| `car-service-april` | 5 | Service in September | Date: the note says "911", but neither "Porsche" nor "April" |
| `raw-summer-tires-storage` | 2 | Summer tires back on the 911 | The storage unit is mentioned only in the raw transcript |
| `miles-diagnosis` | 2 | Reading trouble with Miles | Two notes on one topic; the question is worded like the earlier one |
| `outage-july` | 2 | April outage | Date |
| `priya-goal-in-may` | 2 | One on one in September | Date |

The month is often spelled out only in the title, and the title is not part of the embedded text ([#90](https://github.com/VladyslavSeliukov/VoiceVault/issues/90)).

## Limits

- **Small set.** One question is 3.6 points of hit@k, or 11 points for the questions with filters. A difference of one question proves nothing.
- **Risk of overfitting.** The threshold was compared on the same questions the table reports. A value tuned to two decimals would fit these 34 questions, not new ones. For the same reason, questions are not reworded after a miss.
- **Synthetic notes.** They are cleaner and more alike than real recordings, so scores on a real vault will differ.
- **Search only.** Whether the final answer is correct is not measured here.
