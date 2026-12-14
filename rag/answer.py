"""Answers a question from the retrieved chunks, as a Pydantic object with citations."""
from types import SimpleNamespace

from pydantic import BaseModel, Field

from rag.chunking import Chunk

MODEL = "gpt-4o-mini"   # מודל שתומך בפלט מובנה

SYSTEM = """אתה עונה על שאלות של לקוחות חברת הרכב "אופק רכב".
ענה רק על סמך הקטעים שבתוך <chunk>. אל תשתמש בידע כללי.
לכל טענה בתשובה, הוסף ציטוט: מזהה הקטע וציטוט מדויק מתוכו, מילה במילה.
אם הקטעים לא מספיקים כדי לענות, החזר insufficient_context=true, בלי ציטוטים.
ענה בעברית, במשפטים קצרים."""


class Citation(BaseModel):
    chunk_id: str = Field(description="The chunk id, exactly as it appears in <chunk id=...>")
    quote: str = Field(description="An exact quote from that chunk, word for word")


class Answer(BaseModel):
    answer: str
    citations: list[Citation]
    insufficient_context: bool


def build_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(f'<chunk id="{c.id}">\n{c.text}\n</chunk>' for c in chunks)


def ask(question: str, chunks: list[Chunk], client=None) -> tuple[Answer, object]:
    """Returns the parsed Answer and the token usage. Needs OPENAI_API_KEY in the environment."""
    if client is None:
        from openai import OpenAI
        client = OpenAI()
    response = client.chat.completions.parse(
        model=MODEL,
        max_tokens=4000,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"{build_context(chunks)}\n\nשאלה: {question}"},
        ],
        response_format=Answer,
    )
    usage = response.usage
    # אותם שמות שדות כמו ב-Anthropic, כדי ש-eval_answers.py לא יישבר
    compat = SimpleNamespace(
        input_tokens=usage.prompt_tokens,
        output_tokens=usage.completion_tokens,
    )
    return response.choices[0].message.parsed, compat


def _norm(s: str) -> str:
    return " ".join(s.split())


def verify_citations(answer: Answer, chunks: list[Chunk]) -> list[Citation]:
    texts = {c.id: _norm(c.text) for c in chunks}   # chunk_id -> טקסט מנורמל
    bad = []
    for cit in answer.citations:
        text = texts.get(cit.chunk_id)
        if text is None or _norm(cit.quote) not in text:
            bad.append(cit)
    return bad