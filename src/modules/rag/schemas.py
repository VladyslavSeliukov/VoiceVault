from pydantic import BaseModel


class RagContext(BaseModel):
    """Notes picked to answer one question.

    Attributes:
        found: Paths the search returned, best first.
        sources: Those of them that could be read, in the same order.
        text: Content of the sources, the way it goes into the prompt.
    """

    found: list[str]
    sources: list[str]
    text: str
