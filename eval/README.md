# Evaluation

Measures VoiceVault on questions with known answers, at four levels:

1. **Retrieval**: does the search find the right note?
2. **Answers**: is the answer supported by the notes, and does it contain the facts? Compares `/rag` with the agent behind `/ask`.
3. **Dialogs**: does a system understand a follow-up like "And in July?"? Compares the agent with two versions of `/rag`.
4. **Tools**: does the agent start with the right tool and the right filters? Compares Qwen with Claude Haiku.

The bot's own code is measured, not a copy of it, so a change there shows up in the numbers.

Everything here is synthetic: the notes, the questions and the people in them.

## Layout

| Folder | What is inside |
|---|---|
| `dataset/` | The questions and the notes, and the code that loads and checks them |
| `harness/` | What every eval needs: a separate environment, the index, saving results and progress |
| `retrieval/` | Level 1: the search, its metrics and report |
| `answers/` | Level 2: collecting answers, the judge and its prompts, scores |
| `dialogs/` | Level 3: how each system goes through a dialog; the judging is that of level 2 |
| `tools/` | Level 4: the agent's first tool call |
| `experiments/` | Versions of the agent's prompt, compared as experiments in Langfuse |
| `tests/` | What starts the evals: one `test_*.py` per level, and the pytest setup |
| `results/` | Saved runs |

Each level has its own `schemas.py`. The unit tests of this code are in the main `tests/` folder.

## Data

- **`dataset/vault/`**: 50 processed notes with their raw transcripts, in the format the bot writes. Some are similar on purpose, such as two outages or two car services.
- **`dataset/dataset.yaml`**: 115 questions with the expected notes, facts, tool and, where the question implies them, filters. The usual runs ask the 100 of the first two groups.
- **`dataset/dialogs.yaml`**: 25 dialogs of 2 or 3 turns. Only the last answer is judged.

| Questions | Kind | First group | Second group | The search should | The answer should |
|---|---|---|---|---|---|
| Answer is in a processed note | `processed` | 20 | 30 | Find the note | State the facts |
| Answer is only in the raw transcript | `raw_only` | 8 | 10 | Find the note made from it | State the facts, which takes reading the transcript |
| No answer in the notes | `unanswerable` | 6 | 14 | Find nothing | Say that the notes do not have it |
| Asks to open a note by name | `get_note` | 3 | 3 | Not measured | State the facts |
| Asks about tags | `list_tags` | 3 | 3 | Not measured | State the facts |

The last two kinds are left out of the retrieval eval: tags need no search, and a file name in the question would make the search look better than it is.

The second group was written and committed before anything was measured on it. It is the fair test for whatever was chosen on the first one, such as the score threshold.

The third group, 15 questions of the kind `multi_note`, needs facts from 2 to 6 notes, such as "List everything I paid for the 911 this year". It is hard for a single search on purpose, so its results are always shown on their own.

| Dialogs | Kind | Count | Example of the last turn |
|---|---|---|---|
| Refers to the previous answer | `reference` | 8 | "And who did the work?" |
| Same question about another date or person | `swap` | 6 | "And in July?" |
| Narrows the search by a tag or a date | `narrow` | 4 | "Just the one from July 2026. How long did it last?" |
| Asks about the dialog itself | `about_dialog` | 4 | "Which of the two was more expensive?" |
| No answer in the notes | `unanswerable` | 3 | "Which hotel did we book there?" |

## Running

Requirements:

- a filled `.env`
- a running Docker daemon, for a throwaway Postgres container
- Qdrant: `docker compose up -d qdrant`
- Ollama with the models from `EMBEDDING_MODEL` and `LLM_MODEL`
- for answers and tools, `ANTHROPIC_API_KEY`: Claude is the judge and the second model

```bash
uv run pytest eval/tests/test_retrieval.py -m eval   # a minute
uv run pytest eval/tests/test_tools.py -m eval       # an hour
uv run pytest eval/tests/test_dialogs.py -m eval     # 3 hours
uv run pytest eval/tests/test_answers.py -m eval     # 5.5 hours
```

The times are from a run with `qwen3.5:9b` on a laptop. The suite is not part of CI.

The answers and the dialogs can also be run on Claude, where they take minutes. The agent, the rewriting and `/rag` then all use `ANTHROPIC_MODEL`, although in the bot `/rag` always uses the local model:

```bash
AGENT_PROVIDER=anthropic uv run pytest eval/tests/test_dialogs.py -m eval --label haiku
uv run pytest eval/tests/test_answers.py -m eval --group third --label several-notes
```

Azure OpenAI is one more provider. It needs the `AZURE_OPENAI_*` settings, and without a key the eval signs in as the account of `az login`. `EMBEDDING_PROVIDER=azure` measures the search with vectors made in Azure; the notes are indexed again when it changes. `QDRANT_SCORE_THRESHOLD` was chosen for the local embedding model, so look at the thresholds in the report of the search first:

```bash
EMBEDDING_PROVIDER=azure uv run pytest eval/tests/test_retrieval.py -m eval --label azure
uv run pytest eval/tests/test_tools.py -m eval --provider azure --label azure
AGENT_PROVIDER=azure EMBEDDING_PROVIDER=azure uv run pytest eval/tests/test_answers.py -m eval --label azure
```

The agent takes its tools from the source in `AGENT_TOOLS_SOURCE`. With `mcp` the suite starts its own MCP server over the eval vault and reaches it over HTTP; `MCP_AUTH_TOKEN` has to be set. The option `--provider` leaves one model in the tool eval:

```bash
AGENT_TOOLS_SOURCE=mcp uv run pytest eval/tests/test_tools.py -m eval --provider anthropic --label haiku-mcp-tools   # 3 minutes
```

Runs with different labels can go at the same time. That saves time only on Claude: the local model answers one request after another.

The first run also indexes the notes, which adds up to a minute. Later runs reuse the vectors until the notes, the embedding settings or the indexing code change. Notes go to a separate collection, `eval_notes`; the main collection and database are not touched.

Each eval prints a table and writes `results/<date>_<name>.json` with the metrics, the commit and every single result. A second run on the same day replaces the file, unless it has another `--label`: `--label small-to-big` adds the label to the file name. Low metrics do not fail the run, only a broken measurement does.

**Every long run can be stopped at any time and started again.** Each answer, verdict and tool choice is saved at once to `eval/.progress/`, and the same command continues after the last one. A question cut off by the stop is asked again. This works as long as the commit, the models and the settings are the same and nothing is uncommitted; otherwise the run starts over, so that results of different code are not mixed.

The agent's runs can be sent to [Langfuse](https://langfuse.com), which shows every step of an answer: the prompts, the tool calls, the tokens and the cost. It is turned on for one command, so that the bot never sends real notes. The keys come from `.env`:

```bash
LANGFUSE_ENABLED=true AGENT_PROVIDER=anthropic uv run pytest eval/tests/test_answers.py -m eval --group first --label langfuse
```

A question is a trace in the session `eval:<question id>:<random part>`, and a dialog is a session with a trace per turn. The tags are `eval` and the version of the prompts, such as `prompt:v1`. `/rag`, the judge and the tool eval are not traced.

The 80 runs of the agent on the first group are 1,898 steps in Langfuse and cost $0.08, which is about $0.001 for a question. A typical question takes 4 model calls, one whose search fails takes 9. For the local model Langfuse shows the tokens and no cost.

Versions of the prompt are compared as Langfuse experiments. The first command uploads the 115 questions to a dataset and can be repeated: it changes only what differs. The second does the same and then asks every question twice with every version from `experiments/prompts.py`:

```bash
uv run python -m eval.experiments.sync
LANGFUSE_ENABLED=true AGENT_PROVIDER=anthropic uv run pytest eval/tests/test_prompts.py -m eval --label haiku   # 3 minutes
```

The questions go in parallel, 5 at a time for each run, so this needs a model behind an API. One such run of two versions is about 13,000 steps of the 50,000 a month that are free in Langfuse, and costs about $0.70. On the local model a version is measured with the ordinary eval, one question after another:

```bash
AGENT_PROVIDER=ollama uv run pytest eval/tests/test_answers.py -m eval --prompt v2 --system agent --kind raw_only --label qwen-prompt-v2
```

Saved answers can be judged again without collecting them, for example after a change of the judge's prompt:

```bash
uv run pytest eval/tests/test_answers.py -m eval --answers eval/results/2026-12-26_answers.json
```

## Retrieval

### Metrics

- **hit@k**: share of questions with an expected note among the first k results. It does not show the place inside k.
- **MRR** (mean reciprocal rank): average of 1 / place of the first expected note, 0 if it was not found. It does not show whether a low value comes from many second places or a few complete misses.
- **empty**: for how many of the unanswerable questions nothing was found.

If a question expects two notes, finding one of them counts as a hit. The place of each is in the results file.

### Baseline

`qwen3-embedding:0.6b`, 5 results per question, commit `c0bf47a` ([results](results/2026-12-26_retrieval.json)). The 34 questions of the first group find the same notes as in the [first run](results/2026-12-24_retrieval.json).

| Variant | Questions | hit@1 | hit@3 | hit@5 | MRR | empty |
|---|---|---|---|---|---|---|
| No threshold (the agent's search) | 68 | 76% | 97% | 100% | 0.87 | 0/20 |
| Threshold 0.3 | 68 | 76% | 97% | 100% | 0.87 | 4/20 |
| Threshold 0.5 | 68 | 69% | 82% | 82% | 0.76 | 14/20 |
| Threshold 0.7 | 68 | 15% | 15% | 15% | 0.15 | 20/20 |
| Questions with filters, not applied | 15 | 53% | 87% | 100% | 0.73 | - |
| Questions with filters, applied | 15 | 100% | 100% | 100% | 1.00 | - |
| Second group, 3 notes, threshold 0.3 | 40 | 82% | 98% | 98% | 0.90 | 3/14 |
| Second group, 3 notes, threshold 0.4 | 40 | 82% | 98% | 98% | 0.90 | 5/14 |

An expected note is always among the first five, so hit@5 cannot show an improvement. hit@1 and MRR can.

### Findings

#### The threshold is now 0.4

`/rag` first used 0.5, which removed every expected note in 7 of the 28 questions of the first group, with no error in the log. 0.3 removed none. On the same questions 0.4 looked better still, but a value picked on the questions it is judged by proves little.

The second group settles it. The rule was set before: 0.4 only if it loses no more expected notes than 0.3. With the three notes that `/rag` takes, both find a note for 39 of 40 questions. For the question they miss the note is fourth. Of the 14 questions without an answer 0.4 leaves 5 empty, 0.3 leaves 3.

The margin is small: the lowest score of an expected note is 0.426, and at 0.45 one more question is lost. No threshold solves the rest: "What did I give Claire for her birthday?" has no answer, but the note about her Mother's Day gift scores 0.66, higher than many correct notes. The agent's search has no threshold. It grades the found notes with a model instead.

#### Filters fix questions about dates

The vectors capture the topic much better than the date. Without filters, the April outage comes before the July one when the question is about July. With the right filter, all 15 questions have an expected note in first place.

This is the best case. The filters come from the dataset, not from the agent, and they leave only 1 to 7 notes to choose from. How often the agent sets them itself is measured [below](#tools).

#### The worst questions of the first group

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

Both systems answer every question twice. For every answer the judge, Claude Haiku, gives two verdicts in separate calls:

- **faithful**: share of the answer's claims that are supported by the notes the system saw. It does not show whether the question was answered.
- **facts**: share of the expected facts that the answer states. For a question without an answer the only expected fact is that the answer says so.

They are independent. "The notes do not name the mechanic" is fully faithful and has no facts. For the same reason a system that always refuses would look faithful, so the two are only read together.

An error instead of an answer counts as no facts and is left out of **faithful**.

### Why the judge can be trusted, and how far

- It is another and stronger model than `qwen3.5:9b`, which answers in the bot, so it does not grade its own answers. The comparison of [models](#models) is the exception and is checked there.
- The prompts give rules for the unclear cases, such as rounding, other wording, or "the notes do not say this".
- Code checks each verdict. A verdict that contradicts itself, or loses or rewords a fact, is asked again, and after three bad ones the run fails.
- Before the first run it judged 16 prepared answers with known verdicts, such as an invented name, a wrong number and a false refusal, and got all of them right twice.
- Its temperature cannot be set to 0: Claude Haiku 5.5 does not accept the parameter. How much its verdicts vary on the same answer is not measured yet.

**Calibration: 5 of 5 answers agree, but not with a human.** Five answers, good and bad, were labelled by hand and compared with the verdicts. Agreement means the same "all supported or not" and the same split of facts. The labels were made with Claude Code, which had already seen the verdicts, and one of the five was debatable. This shows that the verdicts can be justified from the notes, not that a person would agree. The [review site](../review/README.md) is made for that; nobody has reviewed enough answers yet.

**faithful** is probably too low. A review of 20 other claims the judge rejected, also done with Claude Code, found 8 right, 8 wrong and 4 debatable. The wrong ones are mostly words repeated from the question. They hit the agent more often, because its answers say more.

### Baseline

100 questions, `qwen3.5:9b` without reasoning, commit `c9fd21c` ([answers](results/2026-12-26_answers.json), [scores](results/2026-12-26_scores.json)). Average of two runs, with the range in brackets if they differ.

| Questions | System | faithful | facts | Errors | Seconds |
|---|---|---|---|---|---|
| `processed` (50) | RAG | 98% (97-98) | 98% | 0 | 26 |
| | Agent | 97% (96-97) | 96% (94-98) | 0 | 52 |
| `raw_only` (18) | RAG | 99% (99-100) | 94% | 0 | 24 |
| | Agent | 84% (84-85) | 25% (22-28) | 0 | 82 |
| `unanswerable` (20) | RAG | 100% (99-100) | 100% | 0 | 13 |
| | Agent | 90% | 88% (85-90) | 0 | 108 |
| `get_note` (6) | RAG | 100% | 100% | 0 | 24 |
| | Agent | 94% (89-98) | 96% (92-100) | 0 | 32 |
| `list_tags` (6) | RAG | 100% | 17% | 0 | 1 |
| | Agent | 71% (58-83) | 77% (70-83) | 0 | 26 |

Errors are counted over both runs, seconds are the median. Judging all 400 answers took 1,097,393 input and 103,529 output tokens of `claude-haiku-5-5`, about $0.16 at $0.10 and $0.50 per million. The answers themselves are free, the model is local.

The two groups compared, over all kinds of questions:

| Group | RAG facts | Agent facts |
|---|---|---|
| First (40) | 90% | 77% (74-80) |
| Second (60) | 95% | 82% (82-83) |

`/rag` is not better on the questions it was tuned on, so the settings do not just fit those.

### Small-to-big

Measured on the 40 questions of the first group, with the threshold still at 0.3. The search compares the question with short processed notes. With small-to-big, `/rag` then gives the model each found note together with its raw transcript, and the agent can ask for a transcript with `include_raw`.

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
| | Agent | 100% | 50% (33-67) \* | 100% | 65% (55-76) \* | 0 | 0 | 38 | 31 |

\* Not caused by small-to-big. There are only 3 questions about tags, so one bad answer costs up to 33 points, and the agent makes tags up about as often with the old description of its tools, see [below](#when-the-agent-does-not-look-it-makes-things-up).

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

The numbers are from the 100 questions unless a finding says otherwise.

#### Transcripts help only when they are always there

`/rag` attaches the transcripts itself and stated the missing detail in 34 of 36 answers to `raw_only` questions. The other two are one question whose note the search does not find among the first three. The agent has to ask for a transcript. It did so in 10 of 36 runs and was right in 9 of them. In the other 26 it never gave the detail, although the description of `get_note` says to open the transcript before giving up.

So the 9B model reads a transcript well, but does not know when it needs one. What the code always does is more reliable here than what the model has to decide.

#### More text costs little accuracy

A small model could lose a fact in the middle of a longer text. That did not happen when small-to-big was added: on the first group `/rag` states the same facts as before on `processed`, `unanswerable` and `get_note` questions.

**faithful** on `processed` fell from 100% to 97% in that run, because of 7 rejected claims in 40 answers. Checked against the notes with Claude Code, 2 are real mistakes: in both runs the answer calls a bumper scratch repaired and its repair pending in the same sentence. Of the other 5, 2 are supported by the notes and 3 are debatable.

#### For a single question, `/rag` is the better choice

It states more facts, invents less and is two to eight times faster, except for questions about tags. The systems differ on 31 of the 100 questions:

| Questions | Better | Why |
|---|---|---|
| 17 of the 18 `raw_only` | RAG | The agent did not open the transcript in one or both runs |
| 4 `processed`, each in one of two runs | RAG | Twice the agent answered without searching, twice it missed the fact |
| 4 `unanswerable` | RAG | In three the agent takes something similar for the answer: a Mother's Day gift for a birthday gift, the trip to Maine for the anniversary, the user's car for Claire's. In one it says that it cannot see the notes |
| 1 `get_note`, in one run | RAG | The agent left out a point |
| The April car service | Agent | It filters by date. For `/rag` the note is fifth, and it takes three |
| The mileage in September | Agent, in one of two runs | The same reason |
| 4 of the 6 about tags | Agent | It can request the list. `/rag` has no access to it, and since the threshold is 0.4 it mostly finds no notes for such a question |

#### When the agent does not look, it makes things up

In 10 of 200 answers it called no tool. Four times it said that it knows nothing about the topic. Six times it invented the answer: three lists of tags, such as "gym" and "movies", and three details together with a note that does not exist:

> I found a note mentioning your dad's operation and a surgeon: "Dr. Sarah Jenkins". This information is from the note `Dad's surgery.md`.

There is no such note, and the surgeon is Dr. Feldman. The bot lists the notes an answer is based on, and here that list is empty, which is the only sign for the user.

Questions about tags are hit most. In a separate check Qwen got three of them 90 times and skipped the tool in 25 cases. With the description `get_note` had before small-to-big it was 21 of 90, so the longer description is not the reason.

When the systems did look and the detail was not in what they saw, they said so.

#### The agent crashed on a search without words

"Look at my notes tagged car..." ended with an error in both runs before small-to-big. Qwen calls the search with a tag but without a query. The tool rejects that and asks to fix the call, and sometimes the model then sent an empty query. It was accepted, its vector has no dimensions, and Qdrant returned an error.

An empty query is now rejected as well ([#94](https://github.com/VladyslavSeliukov/VoiceVault/issues/94)). In the 200 answers and 50 dialogs measured since then the agent did not fail once.

#### The agent takes the date of a note for the date of the event

It answers that the brakes were replaced on May 16, but the note gives no date. May 16 is the day it was recorded: the search results show it as `created`, and the agent repeats it as a fact.

#### Two wrong answers, followed through their traces

On the first group the agent misses two facts in every saved run, on Qwen and on Haiku. Both are only in transcripts, and `/rag` states both in every run since small-to-big. The traces of two runs on `claude-haiku-5-5` ([answers](results/2026-12-30_answers-langfuse.json), [scores](results/2026-12-30_scores-langfuse.json)) show that they fail at different steps.

"Which storage unit are the summer wheels in?" The unit, B14, is named in the note about the *winter* tires: that day the summer set was driven to the storage.

| Step | What happened | |
|---|---|---|
| Search | Five notes, `Winter tires for the 911.md` is fourth | Right |
| Grading | Relevant: the rest of the text may name the unit | Right |
| Choice of a note | Opens only `Summer tires back on the 911.md`, with its transcript | **Wrong** |
| Answer | "I found no notes" about the storage | A consequence |

"What is the internal name of the reporting product we are killing off?" The name, Sunbeam, is in the transcript of the note about the roadmap.

| Step | What happened | |
|---|---|---|
| Search | Two searches at once, which find `Roadmap priorities for next year.md` | Right |
| Grading | "None of the notes mention a reporting product". The grader sees the first 200 characters of a note, and the reporting module comes after them | **Wrong** |
| Two rewrites | In one run the note is found again and rejected again; nothing is opened | A consequence |
| Answer | "I found no notes" about it | A consequence |

So the search is not the problem. The agent decides by the beginning of a note whether it is worth opening, while `/rag` always gets the full text and the transcripts of the first three.

In a trial run before these, which is not saved, the agent also wrote about the first question that the winter note "doesn't mention storage either", although it had never opened it.

## Dialogs

25 dialogs, two runs, commit `c9fd21c` ([answers](results/2026-12-26_dialog-answers.json), [scores](results/2026-12-26_dialog-scores.json)). Three systems answer the last turn:

- **RAG**: `/rag` as it is. It has no memory, so it gets only the last turn.
- **RAG + rewriting**: one model call turns a follow-up into a question that makes sense alone, then `/rag` answers it. This is an experiment in `dialogs/`, the bot does not have it.
- **Agent**: `/ask` with the whole dialog.

The judge gets the last turn written out in full, the systems do not. The time is that of the last answer, rewriting included.

| Dialogs | System | faithful | facts | Errors | Seconds |
|---|---|---|---|---|---|
| `reference` (8) | RAG | 97% (96-98) | 12% | 0 | 9 |
| | RAG + rewriting | 93% (90-96) | 94% (88-100) | 0 | 33 |
| | Agent | 98% (97-100) | 56% (50-62) | 0 | 33 |
| `swap` (6) | RAG | 98% (98-99) | 33% | 0 | 1 |
| | RAG + rewriting | 98% (96-100) | 92% (83-100) | 0 | 35 |
| | Agent | 96% (94-97) | 100% | 0 | 65 |
| `narrow` (4) | RAG | 97% (96-98) | 0% | 0 | 33 |
| | RAG + rewriting | 97% (94-100) | 75% | 0 | 32 |
| | Agent | 100% | 88% (75-100) | 0 | 48 |
| `about_dialog` (4) | RAG | 94% (88-100) | 0% | 0 | 8 |
| | RAG + rewriting | 98% (96-100) | 75% | 0 | 39 |
| | Agent | 96% (92-100) | 62% (50-75) | 0 | 30 |
| `unanswerable` (3) | RAG | 100% | 100% | 0 | 1 |
| | RAG + rewriting | 100% | 100% | 0 | 23 |
| | Agent | 97% (93-100) | 100% | 0 | 44 |
| **All (25)** | RAG | 97% (96-98) | **24%** | 0 | 1 |
| | RAG + rewriting | 96% (95-98) | **88%** | 0 | 34 |
| | Agent | 97% (96-99) | **78%** (76-80) | 0 | 41 (32-49) |

Judging took 406,657 input and 42,090 output tokens, about $0.06.

### Findings

#### On the local model the agent does not earn its place

The rule in [#92](https://github.com/VladyslavSeliukov/VoiceVault/issues/92): the agent stays if it states clearly more facts on the dialogs than `/rag` with rewriting, by more than the two runs differ. On `qwen3.5:9b` it states fewer, 78% against 88%, and is not faster. A stronger model changes this, see [Models](#models).

#### Memory is not what the agent loses by

It understands follow-ups as well as the rewriting does. The difference comes from four dialogs whose last answer is only in a transcript:

| Dialogs | RAG + rewriting | Agent |
|---|---|---|
| 4 that need a transcript, 2 runs | 7 of 8 | 1 of 8 |
| The other 21, 2 runs | 37 of 42 | 38 of 42 |

It is the same weakness as with single questions. An agent that always got the transcripts might catch up, but that is not measured.

#### Where the rewriting fails

- **It can lose the topic.** "And in July?" after a question about an outage once became "What went wrong in July 2026?", and the search found other notes.
- **It cannot filter.** For "Only the notes tagged car from May 2026" the agent sets the tag and the dates, while `/rag` searches by meaning only and misses the note in both runs.
- **One dialog is ambiguous.** "What is the difference between them?" was meant about two prices, but all systems compare the contractors. It counts as a miss for all three and was not reworded after the run.

## Models

Is the agent weak as an approach, or is the 9B model too small for it? Both systems, `/rag` and the agent, answer on `qwen3.5:9b` and on `claude-haiku-5-5`, both without reasoning.

**Rule, set before the run.** The agent is worth keeping if on Haiku it states clearly more facts than `/rag` on Haiku, by more than the two runs differ, on the dialogs or on the questions that take several notes, and not clearly fewer on the 100 single questions.

Facts, average of two runs with the range in brackets if they differ, and the median time of an answer. In the dialogs `/rag` rewrites the follow-ups.

| Questions | Qwen, RAG | Qwen, agent | Haiku, RAG | Haiku, agent |
|---|---|---|---|---|
| Single (100) | **93%** | 80% (80-81) | 92% | **98%** (97-98) |
| Dialogs (25) | **88%** | 78% (76-80) | 92% (88-96) | 92% |
| Several notes (15) | 79% | **87%** (84-90) | 79% (76-81) | **96%** |
| Seconds, single | 24 | 55 | 3 | 5 |
| Seconds, dialogs | 34 | 47 | 3 | 1 |
| Seconds, several notes | 38 | 101 | 2 | 5 |

The single questions by kind:

| Questions | Qwen, RAG | Qwen, agent | Haiku, RAG | Haiku, agent |
|---|---|---|---|---|
| `processed` (50) | 98% | 96% (94-98) | 98% | 100% |
| `raw_only` (18) | 94% | **25%** (22-28) | 89% | **86%** (83-89) |
| `unanswerable` (20) | 100% | 88% (85-90) | 100% | 100% |
| `get_note` (6) | 100% | 96% (92-100) | 100% | 100% |
| `list_tags` (6) | 17% | 77% (70-83) | 17% | 100% |

No run had an error. The share of supported claims (**faithful**) is 95% to 100% everywhere except for the agent on Qwen with single questions, 91%.

Saved runs: Haiku on the [first](results/2026-12-26_scores-haiku-first.json) and [second](results/2026-12-26_scores-haiku-second.json) group, the [dialogs](results/2026-12-26_dialog-scores-haiku.json) and [several notes](results/2026-12-26_scores-haiku-several-notes.json); Qwen on [several notes](results/2026-12-26_scores-qwen-several-notes.json), with the rest in the sections above. Judging these five runs cost about $0.30.

### Findings

#### By the rule the agent stays

On Haiku it states 96% of the facts of questions that take several notes, `/rag` 79%. On single questions it is ahead too, 98% against 92%, and the dialogs are a draw.

#### The model was the weak part, not the approach

`/rag` gains nothing from the stronger model: its code makes the decisions, and the model only reads. The agent makes the decisions itself, and here the 9B model fails:

| What the agent has to decide | Qwen | Haiku |
|---|---|---|
| Open the transcript when the note has no answer, of 36 answers | 10 | 33 |
| Answer without calling a tool, of 200 answers | 10 | 0 |

#### Where the agent is worth its price

- **Facts spread over several notes.** `/rag` takes three notes, so it cannot list five expenses or six notes of October. The agent can search again and filter by date. This holds on Qwen as well, 87% against 79%.
- **Tags**, whose list `/rag` cannot see. They make up most of the lead on single questions: without them it is a draw on Haiku, 97% each.

For looking up one fact `/rag` on the local model is as good as anything here, and the notes stay on the machine. With Haiku in the bot they would be sent to Anthropic.

#### The judge does not favor its own model

Haiku judges answers of Haiku here. As a check, the 904 facts with a number were also looked for in the answers with a plain text search. It agrees with the judge on 97%. Of the 23 differences 8 are on Haiku's answers, and almost all are another form of the same value, such as "10-mile run" for "10 miles".

## Prompts

The [traces](#two-wrong-answers-followed-through-their-traces) show that the agent gives up too early: it opens one note, chosen by its title, or none. Three versions of its system prompt are compared. The other prompts and the code are the same.

- **`v1`**: the prompt until now. "Use `get_note` to read a note in full when that is not enough."
- **`v2`**: before it gives up, the agent reads every found note that touches the subject, up to three at once, with the transcripts. It must not say what is in a note it has not read.
- **`v3`**: `v2`, but only about notes on the subject, and the agent must not mention its rules or how it searched.

**Rule, set before the run.** A new version replaces `v1` if it states more facts, by more than its runs differ, does not invent more when there is no answer, and is not worse on the local model, which the bot uses.

![Three questions on which v1 misses facts, side by side with v2 and v3 in Langfuse](results/2026-12-30_prompts-in-langfuse.png)

Two runs each on 2026-12-30, **facts** as the average with the range in brackets. Bold: better than `v1`, and the ranges do not overlap.

| Model | Questions | v1 | v2 | v3 |
|---|---|---|---|---|
| Haiku | Single (100) | 98% (97-98) | **99%** | 98% (98-99) |
| | of these `raw_only` (18) | 86% (83-89) | **94%** | 92% (89-94) |
| | of these `unanswerable` (20) | 100% | 100% | 100% |
| | Several notes (15) | 98% | 98% | 93% (89-98) |
| Qwen | `raw_only` (18) | 25% (22-28)* | **72%** | **75%** (72-78) |
| | `unanswerable` (20) | 88% (85-90)* | 90% | **95%** |
| | `processed`, first group (20) | 98% (95-100)* | 99% (98-100) | 100% |
| | Several notes (15) | 82% (79-85) | 84% (82-86) | 76% (70-81) |

\* From the run of 2026-12-26: the prompt and the tools were the same.

One of the 40 `unanswerable` answers of `v2` is an error of Qdrant on an overloaded machine. It counts as wrong.

### Findings

#### The bot now uses v2

On Qwen the agent finds almost three times as many details from transcripts, and the share of supported claims on these questions grows from 84% to 96%. This is not a fit to the questions the traces came from: on the 10 of the second group it is 25% against 75%. The rule is met.

`v3` is as good on details, but loses facts on questions about several notes, on both models. "For each outage we had, tell me how long it lasted" is wrong in both of its runs and right or almost right in all runs of the others. Why is not known: its traces show worse searches, such as the single word "outage", and no rule of `v3` is about searching.

#### On Haiku alone the choice would have been a guess

There `v1` already states 98% of the facts, so the versions differ by one or two questions of 100. That is noise. A prompt has to be measured on the model it will run on.

#### What v2 costs

- **Time.** Questions about several notes take Qwen 100 seconds instead of 73. Single questions do not get slower.
- **Money.** On Haiku a question costs $0.00108 instead of $0.00099.
- **Context.** Three transcripts of 2,000 tokens did not fit into the 8,192 of the local model, so a transcript is now cut at 1,500. The transcripts of the eval are shorter and do not show this.

#### What v2 does not fix

- **The storage unit on Qwen.** The question the prompt was written for is right on Haiku in both runs, and on Qwen still wrong.
- **"Sunbeam".** The grader rejects the right note before the agent can read it, so a prompt of the agent cannot help.
- **Its rules can leak.** One of 230 answers on Haiku told the user that "Rule 4 asks me to read the full transcripts". The rule and the hint after the last failed search ask for opposite things there. It did not happen on Qwen.

#### Runs of the same prompt differ more than two of them show

`v1` was measured twice on the questions about several notes: 87% (84-90) on December 26 and 82% (79-85) on December 30. So a difference of 5 points on 15 questions means nothing, even when the ranges do not overlap.

## Tools

Only the first step of the agent runs, and the tool is not executed. Two runs over all 100 questions, commit `c9fd21c` ([results](results/2026-12-26_tools.json)).

- **right tool**: share of questions where the first call is the expected tool.
- **filters set**: share of the 15 questions naming a tag or a date where the search has exactly these filters.
- **none invented**: share of the other 73 search questions where the search has no filters.

A question where the agent did not search counts as wrong in both.

| Model | right tool | filters set | none invented |
|---|---|---|---|
| `qwen3.5:9b` | 96% (94-98) | 57% (53-60) | 95% (92-97) |
| `claude-haiku-5-5` | 100% | 87% | 98% (97-99) |

Claude used 258,808 input and 15,347 output tokens, about $0.03.

- **Dates work, tags often do not.** Both models turn "in July 2026" into the right days, Qwen with a few misses. Qwen ignores the tag in "check my finance notes" and "my health notes" every time. Claude uses the first and ignores the second.
- **Qwen sometimes answers without looking**, in 8 of 200 cases, although every question needs a tool. What it leads to is described [above](#when-the-agent-does-not-look-it-makes-things-up).
- **A wrong filter is worse than none**, because it hides the note. That did not happen. The only filters nobody asked for are the dates of a whole year, twice for Qwen and three times for Claude. In four of these five cases the question says "this year", so it is rather the dataset that should expect them.

On the first 40 questions the eval also ran before (`74579f2`, [results](results/2026-12-25_tools.json)) and after (`87e8d68`, [results](results/2026-12-26_tools-small-to-big.json)) the agent got `include_raw` and a longer description of `get_note`. The choice of the first tool stayed the same: 95% for Qwen and 100% for Claude both times.

### Tools from the MCP server

Does the agent work the same when its tools come from the MCP server? Claude Haiku, two runs each, both sources at the same time on commit `cacd794`:

| Tools from | right tool | filters set | none invented | input tokens per question |
|---|---|---|---|---|
| the worker itself ([results](results/2026-12-26_tools-haiku-local-tools.json)) | 100% | 90% (87-93) | 97% | 1,293 |
| the MCP server ([results](results/2026-12-26_tools-haiku-mcp-tools.json)) | 100% | 90% (87-93) | 97% | 1,323 |

The numbers are equal, and so are the questions with wrong filters. The 30 extra tokens are `additionalProperties: false`, which FastMCP adds to every schema.

This eval does not run the tools, so the 15 questions that take several notes were also answered in full:

| Agent, tools from | facts | faithful | failed | median seconds |
|---|---|---|---|---|
| the worker itself ([results](results/2026-12-26_scores-haiku-local-tools.json)) | 96% (93-98) | 98% (97-99) | 0 | 5.2 |
| the MCP server ([results](results/2026-12-26_scores-haiku-mcp-tools.json)) | 98% | 98% (97-99) | 0 | 5.4 |

The differences are within the range of two runs. The server ran on the same machine, so the time says nothing about a slow network.

Qwen was not measured: Ollama gets exactly the same request from both sources, because its client drops the extra field. A run would only show how much the answers vary.

## Limits

- **Still a small set.** In the retrieval eval one question is 1.5 points of hit@k, or 7 points for the questions with filters. A difference of one question proves nothing.
- **Risk of overfitting.** The second group was fair for the threshold only once. A next choice made on these 100 questions needs new ones to prove it. For the same reason, questions are not reworded after a miss.
- **Synthetic notes.** They are cleaner and more alike than real recordings, so scores on a real vault will differ.
- **Two runs.** They show how much the answers vary, but are too few for small differences: one `raw_only` question is 6 points of **facts**.
- **One model wrote it all.** The notes, the questions and the expected facts were written with Claude, and Claude is the judge.
- **Several notes, one author.** The third group was written after it was known that `/rag` takes three notes, to test exactly that. It shows where the agent helps, not how often users ask such questions.
- **Few dialogs.** There are 3 to 8 of a kind, so one dialog is up to 33 points of its row. Only the total is worth comparing. All are short, and the memory of a long dialog is not measured.
- **First call only.** The tool eval does not show whether the agent recovers from a wrong first step.
- **One try.** The bot retries a failed agent run up to three times, the eval does not.
