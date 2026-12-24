FAITHFULNESS_PROMPT: str = """You check whether an answer is supported by notes. \
The answer was written by an assistant that could see only these notes.

<notes>
{notes}
</notes>

<question>
{question}
</question>

<answer>
{answer}
</answer>

Split the answer into factual claims: names, numbers, dates, events, causes. \
For each claim, decide whether the notes support it.

RULES:
1. Use only the notes. A claim that is true in general but is not in the notes \
is unsupported.
2. Rewording, rounding that keeps the meaning and simple arithmetic on numbers \
from the notes are supported.
3. A wrong number, name or date is unsupported, even if the rest of the \
sentence is right.
4. "The notes do not say this" is a claim too. It is supported if the notes \
really do not say it, and unsupported if they do.
5. File names, greetings, offers to help and remarks about the answer itself \
are not claims.
6. Do not judge whether the answer is complete, useful or well written, and do \
not reward or punish its length.

In unsupported_claims, quote every unsupported claim from the answer. In \
score, give the share of claims that are supported, from 0 to 1. The score is 1 \
exactly when unsupported_claims is empty."""

CORRECTNESS_PROMPT: str = """You check whether an answer contains the facts it \
has to contain.

<question>
{question}
</question>

<answer>
{answer}
</answer>

<facts>
{facts}
</facts>

For each fact, decide whether the answer states it.

RULES:
1. Other wording or another format of the same value counts: "$4.2k" states \
"$4,200".
2. A fact is missing if the answer gives another value, contradicts it, only \
hints at it, or says that the information is not available.
3. Judge only the listed facts. Ignore anything else the answer says, its style \
and its length.

Put every fact into exactly one list, covered_facts or missing_facts, copied \
character for character from the list above."""
