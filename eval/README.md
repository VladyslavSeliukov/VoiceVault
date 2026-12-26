# Evaluation

Measures VoiceVault on questions with known answers, at three levels:

1. **Retrieval**: does the search find the right note?
2. **Answers**: is the answer supported by the notes, and does it contain the facts? Compares `/rag` with the agent behind `/ask`.
3. **Tools**: does the agent start with the right tool and the right filters? Compares Qwen with Claude Haiku.

The bot's own code is measured, not a copy of it, so a change there shows up in the numbers.

Everything here is synthetic: the notes, the questions and the people in them.

## Layout

| Folder | What is inside |
|---|---|
| `dataset/` | The questions and the notes, and the code that loads and checks them |
| `harness/` | What every eval needs: a separate environment, the index, saving results |
| `retrieval/` | Level 1: the search, its metrics and report |
| `answers/` | Level 2: collecting answers, the judge and its prompts, scores |
| `tools/` | Level 3: the agent's first tool call |
| `tests/` | What starts the evals: one `test_*.py` per level, and the pytest setup |
| `results/` | Saved runs |

Each level has its own `schemas.py`. The unit tests of this code are in the main `tests/` folder.

## Data

- **`dataset/vault/`**: 50 processed notes with their raw transcripts, in the format the bot writes. Some are similar on purpose, such as two outages or two car services.
- **`dataset/dataset.yaml`**: 40 questions with the expected notes, facts, tool and, where the question implies them, filters.

| Questions | Kind | Count | The search should | The answer should |
|---|---|---|---|---|
| Answer is in a processed note | `processed` | 20 | Find the note | State the facts |
| Answer is only in the raw transcript | `raw_only` | 8 | Find the note made from it | State the facts, which takes reading the transcript |
| No answer in the notes | `unanswerable` | 6 | Find nothing | Say that the notes do not have it |
| Asks to open a note by name | `get_note` | 3 | Not measured | State the facts |
| Asks about tags | `list_tags` | 3 | Not measured | State the facts |

The last two kinds are left out of the retrieval eval: tags need no search, and a file name in the question would make the search look better than it is.

## Running

Requirements:

- a filled `.env`
- a running Docker daemon, for a throwaway Postgres container
- Qdrant: `docker compose up -d qdrant`
- Ollama with the models from `EMBEDDING_MODEL` and `LLM_MODEL`
- for answers and tools, `ANTHROPIC_API_KEY`: Claude is the judge and the second model

```bash
uv run pytest eval/tests/test_retrieval.py -m eval   # a minute
uv run pytest eval/tests/test_tools.py -m eval       # 25 minutes
uv run pytest eval/tests/test_answers.py -m eval     # 3 hours
```

The times are from a run with `qwen3.5:9b` on a laptop. The suite is not part of CI.

The first run also indexes the notes, which adds up to a minute. Later runs reuse the vectors until the notes, the embedding settings or the indexing code change. Notes go to a separate collection, `eval_notes`; the main collection and database are not touched.

Each eval prints a table and writes `results/<date>_<name>.json` with the metrics, the commit and every single result. A second run on the same day replaces the file, unless it has another `--label`: `--label small-to-big` adds the label to the file name. Low metrics do not fail the run, only a broken measurement does.

Collecting answers can be stopped and started again: it continues from the last answer as long as the commit, the models and the settings are the same and nothing is uncommitted. Saved answers can be judged again without collecting them, for example after a change of the judge's prompt:

```bash
uv run pytest eval/tests/test_answers.py -m eval --answers eval/results/2026-12-25_answers.json
```

## Retrieval

### Metrics

- **hit@k**: share of questions with an expected note among the first k results. It does not show the place inside k.
- **MRR** (mean reciprocal rank): average of 1 / place of the first expected note, 0 if it was not found. It does not show whether a low value comes from many second places or a few complete misses.
- **empty**: for how many of the unanswerable questions nothing was found.

If a question expects two notes, finding one of them counts as a hit. The place of each is in the results file.

### Baseline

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

### Findings

#### The score threshold was dropping answers

`/rag` used a threshold of 0.5. It removed every expected note in 7 of 28 questions, so the user would get "nothing found" or an answer based on other notes, with no error in the log.

The default is now 0.3, which removes none of them. `/rag` still misses one, because it takes only three notes and the expected one is fifth. The price is that it filters little: only one of the six unanswerable questions comes back empty. A lost note cannot be recovered, while an irrelevant one still meets the prompt, which tells the model to answer only from the notes.

No threshold solves this completely. "What did I give Claire for her birthday?" has no answer, but the note about her Mother's Day gift scores 0.66, higher than most correct notes.

The agent's search has no threshold. It grades the found notes with a model instead.

#### Filters fix questions about dates

The vectors capture the topic much better than the date. Without filters, the April outage comes before the July one when the question is about July. With the right filter, all nine questions have an expected note in first place.

This is the best case. The filters come from the dataset, not from the agent, and they leave only 1 to 7 notes to choose from. How often the agent sets them itself is measured [below](#tools).

#### The five worst questions

No question missed completely. In these the expected note lost to another one by the widest margin:

| Question | Place | First result | Why |
|---|---|---|---|
| `car-service-april` | 5 | Service in September | Date: the note says "911", but neither "Porsche" nor "April" |
| `raw-summer-tires-storage` | 2 | Summer tires back on the 911 | The storage unit is mentioned only in the raw transcript |
| `miles-diagnosis` | 2 | Reading trouble with Miles | Two notes on one topic; the question is worded like the earlier one |
| `outage-july` | 2 | April outage | Date |
| `priya-goal-in-may` | 2 | One on one in September | Date |

The month is often spelled out only in the title, and the title is not part of the embedded text ([#90](https://github.com/VladyslavSeliukov/VoiceVault/issues/90)).

## Answers

Both systems answer all 40 questions twice. For every answer the judge, Claude Haiku, gives two verdicts in separate calls:

- **faithful**: share of the answer's claims that are supported by the notes the system saw. It does not show whether the question was answered.
- **facts**: share of the expected facts that the answer states. For a question without an answer the only expected fact is that the answer says so.

They are independent. "The notes do not name the mechanic" is fully faithful and has no facts. For the same reason a system that always refuses would look faithful, so the two are only read together.

An error instead of an answer counts as no facts and is left out of **faithful**.

### Why the judge can be trusted, and how far

- It is another and stronger model than the one that answers, so it does not grade its own answers.
- The prompts give rules for the unclear cases, such as rounding, other wording, or "the notes do not say this".
- Code checks each verdict. A verdict that contradicts itself, or loses or rewords a fact, is asked again, and after three bad ones the run fails.
- Before the first run it judged 16 prepared answers with known verdicts, such as an invented name, a wrong number and a false refusal, and got all of them right twice.
- Its temperature cannot be set to 0: Claude Haiku 5.5 does not accept the parameter. How much its verdicts vary on the same answer is not measured yet.

**Calibration: 5 of 5 answers agree, but not with a human.** Five answers, good and bad, were labelled by hand and compared with the verdicts. Agreement means the same "all supported or not" and the same split of facts. The labels were made with Claude Code, which had already seen the verdicts, and one of the five was debatable. This shows that the verdicts can be justified from the notes, not that a person would agree.

**faithful** is probably too low. A review of 20 other claims the judge rejected, also done with Claude Code, found 8 right, 8 wrong and 4 debatable. The wrong ones are mostly words repeated from the question. They hit the agent more often, because its answers say more.

### Small-to-big

The search compares the question with short processed notes. With small-to-big, `/rag` then gives the model each found note together with its raw transcript, and the agent can ask for a transcript with `include_raw`.

`qwen3.5:9b` answers without reasoning. Before: commit `242a4a8` ([answers](results/2026-12-25_answers.json), [scores](results/2026-12-25_scores.json)). After: commit `87e8d68` ([answers](results/2026-12-26_answers-small-to-big.json), [scores](results/2026-12-26_scores-small-to-big.json)). Average of two runs, with the range in brackets if they differ.

| Questions | System | faithful before | after | facts before | after | Errors before | after | Seconds before | after |
|---|---|---|---|---|---|---|---|---|---|
| `processed` (20) | RAG | 100% | 97% (96-97) | 95% | 95% | 0 | 0 | 23 | 36 |
| | Agent | 92% (91-92) | 94% (94-95) | 94% (92-95) | 100% | 2 | 0 | 72 | 71 |
| `raw_only` (8) | RAG | 100% | 98% (97-100) | **0%** | **100%** | 0 | 0 | 25 | 33 |
| | Agent | 99% (98-100) | 96% (92-100) | **0%** | **31%** (25-38) | 0 | 0 | 121 | 98 |
| `unanswerable` (6) | RAG | 97% | 100% | 100% | 100% | 0 | 0 | 22 | 32 |
| | Agent | 89% (78-100) | 86% (83-88) | 83% | 83% | 0 | 0 | 168 | 163 |
| `get_note` (3) | RAG | 97% (93-100) | 97% (96-97) | 100% | 100% | 0 | 0 | 26 | 36 |
| | Agent | 97% (93-100) | 93% | 100% | 92% (83-100) | 0 | 0 | 49 | 45 |
| `list_tags` (3) | RAG | 98% (95-100) | 96% (95-97) | 45% | 48% (45-52) | 0 | 0 | 23 | 29 |
| | Agent | 100% | 50% (33-67) | 100% | 65% (55-76) | 0 | 0 | 38 | 31 |

Errors are counted over both runs, seconds are the median. Judging all 160 answers took 483,568 input and 46,017 output tokens of `claude-haiku-5-5`, about $0.07 at $0.10 and $0.50 per million. The answers themselves are free, the model is local.

The context window also grew between the runs, from 4096 to 8192 tokens. The longest prompt before was about 2,900 tokens, so the larger window alone changes nothing.

**Decision: on by default in `/rag`** (`RAG_SMALL_TO_BIG`). The rule was written down before the run:

| Rule | Result |
|---|---|
| `/rag` states at least 75% of the `raw_only` facts | 100% in both runs |
| It loses at most one `processed` and one `unanswerable` question | None lost |
| Its median time over all questions at most doubles | From 23 to 33 seconds, 1.4 times |

The time is a cautious estimate: another project used the laptop during part of the first run. That run took 39 seconds, the second 30.

### Findings

#### Transcripts help only when they are always there

`/rag` attaches the transcripts itself and stated the missing detail in all 16 answers to `raw_only` questions. The agent has to ask for a transcript. It did so in 5 of 16 runs and was right in all 5. In the other 11 it answered without one, although the description of `get_note` says to open the transcript before giving up.

So the 9B model reads a transcript well, but does not know when it needs one. What the code always does is more reliable here than what the model has to decide.

#### More text costs little accuracy

A small model could lose a fact in the middle of a longer text. That did not happen: `/rag` states the same facts as before on `processed`, `unanswerable` and `get_note` questions.

**faithful** on `processed` fell from 100% to 97%, because of 7 rejected claims in 40 answers. Checked against the notes with Claude Code, 2 are real mistakes: in both runs the answer calls a bumper scratch repaired and its repair pending in the same sentence. Of the other 5, 2 are supported by the notes and 3 are debatable.

#### For looking up a fact, `/rag` is the better choice

Where the answer is in a note, both state about the same share of facts, and the agent takes twice as long (three times before small-to-big). A search takes it at least three model calls: choose a tool, grade the results, answer.

The facts differ on these questions:

| Question | Better | Why |
|---|---|---|
| 6 of the 8 `raw_only` questions | RAG | The agent did not open the transcript in one or both runs |
| A birthday gift that is not in the notes | RAG | The agent presents a Mother's Day gift as the answer |
| Main points of the podcast notes | RAG | In one of two runs the agent left out a point |
| The April car service | Agent | It filters by date. For `/rag` the note is fifth, and it takes three |
| Two questions about which tags exist | Neither | `/rag` sees only the tags of the three notes it found. The agent can request the list, but often did not, see below |

These numbers cannot settle whether the agent is needed. Every question is asked on its own, while follow-up questions, which only the agent supports, are not measured. [#92](https://github.com/VladyslavSeliukov/VoiceVault/issues/92) includes 25 dialogs and a rule for the decision.

#### The agent sometimes makes up the list of tags

In 3 of the 4 answers to "What tags do I have?" and "Which categories can my notes be filed under?" the agent did not call `list_tags` and invented the tags, such as "gym" or "recipes". Before small-to-big all 4 were right.

The new description of `get_note` is not the reason. In a separate check Qwen got the three questions about tags 30 times each with the old and the new description, and skipped the tool 21 and 25 times out of 90. Such a difference is chance. So the 100% before was luck, and the agent cannot be trusted with these questions: about one time in four it answers without looking.

#### Neither invents what only the transcript knows

When a system did not see the transcript, it said that the detail is not in the notes and did not make up a name, price or date. That holds for all 32 answers before small-to-big and for the 11 of the agent after it.

#### The agent crashed on a search without words

"Look at my notes tagged car..." ended with an error in both runs before small-to-big. Qwen calls the search with a tag but without a query. The tool rejects that and asks to fix the call, and sometimes the model then sent an empty query. It was accepted, its vector has no dimensions, and Qdrant returned an error.

An empty query is now rejected as well ([#94](https://github.com/VladyslavSeliukov/VoiceVault/issues/94)). The results above are from before this fix; in the runs after small-to-big the model happened to send a real query.

#### The agent takes the date of a note for the date of the event

It answers that the brakes were replaced on May 16, but the note gives no date. May 16 is the day it was recorded: the search results show it as `created`, and the agent repeats it as a fact.

## Tools

Only the first step of the agent runs, and the tool is not executed. Two runs over all 40 questions, before (`74579f2`, [results](results/2026-12-25_tools.json)) and after (`87e8d68`, [results](results/2026-12-26_tools-small-to-big.json)) the agent got `include_raw` and a longer description of `get_note`.

- **right tool**: share of questions where the first call is the expected tool.
- **filters set**: share of the 9 questions naming a tag or a date where the search has exactly these filters.
- **none invented**: share of the other 25 search questions where the search has no filters.

A question where the agent did not search counts as wrong in both.

| Model | right tool before | after | filters set before | after | none invented before | after |
|---|---|---|---|---|---|---|
| `qwen3.5:9b` | 95% | 95% | 56% | 56% | 98% (96-100) | 94% (92-96) |
| `claude-haiku-5-5` | 100% | 100% | 78% | 78% | 100% | 100% |

Claude used about 100,000 input and 6,000 output tokens per run of the eval, about $0.01.

- **The new description did not change the choice of the first tool.** For Qwen **none invented** fell by 2 of 50 answers, from one miss to three. In all of them it called no tool; it never set a wrong filter.
- **Dates work, tags do not.** Both models turn "in July 2026" into the right days. Both ignore the tag in "my running notes" and "check my finance notes".
- **Qwen sometimes answers without looking.** That happened in 4 of 80 cases before the change and in 3 of 80 after it, although every question needs a tool. What it leads to is described [above](#the-agent-sometimes-makes-up-the-list-of-tags).
- **A wrong filter is worse than none**, because it hides the note. That did not happen: the mistakes were missing filters, not wrong ones.

## Limits

- **Small set.** In the retrieval eval one question is 3.6 points of hit@k, or 11 points for the questions with filters. A difference of one question proves nothing.
- **Risk of overfitting.** The threshold was compared on the same questions the table reports. A value tuned to two decimals would fit these 34 questions, not new ones. For the same reason, questions are not reworded after a miss.
- **Synthetic notes.** They are cleaner and more alike than real recordings, so scores on a real vault will differ.
- **Two runs.** They show how much the answers vary, but are too few for small differences: one `processed` question is 5 points of **facts**.
- **One model wrote it all.** The notes, the questions and the expected facts were written with Claude, and Claude is the judge.
- **No dialogs.** Every question is asked on its own, so the memory of the agent is not measured ([#92](https://github.com/VladyslavSeliukov/VoiceVault/issues/92)).
- **First call only.** The tool eval does not show whether the agent recovers from a wrong first step.
- **One try.** The bot retries a failed agent run up to three times, the eval does not.
