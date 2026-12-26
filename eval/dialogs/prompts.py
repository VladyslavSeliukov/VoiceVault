STANDALONE_QUESTION_PROMPT: str = """Below is a dialog about the user's personal \
notes and the user's next question. Rewrite the next question so that it makes \
sense without the dialog.

<dialog>
{dialog}
</dialog>

<next_question>
{question}
</next_question>

RULES:
1. Replace words like "it", "there" or "the other one" with what they refer to, \
and add the topic if the question leaves it out.
2. Keep names, dates and numbers from the dialog that the question depends on.
3. If the question already makes sense alone, repeat it unchanged.
4. Do not answer the question and do not add anything the user did not ask.

Reply with the question only, without quotes or explanations."""
