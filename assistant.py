"""Answer questions from the chunks stored in a Qdrant collection.

Run ingest.py first to fill the collection.
Usage: uv run python assistant.py --collection <name>
"""
import argparse
import os
import sys

from dotenv import load_dotenv
from groq import Groq

from lecturelens.common import (
    format_timestamp,
    get_embedding_model,
    get_qdrant_client,
    video_link,
)

load_dotenv()
llm_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
LLM_MODEL = "openai/gpt-oss-120b"

# If even the best chunk scores below this, the video almost certainly doesn't
# cover the question, so we skip the LLM. Picked from what we've seen so far:
# real questions score ~0.5, "how do i bake bread" scored ~0.15.
# Rough guess: a proper test set (V4) is how to choose it well.
MIN_SCORE = 0.3

SYSTEM_PROMPT = """You answer questions about a lecture video using ONLY the transcript excerpts you are given.

Rules:
- Use only information stated in the excerpts. Do not add facts, examples, terms or advice from your own knowledge, even if they would be helpful.
- After each claim, cite the timestamp of the excerpt it comes from, exactly as written, e.g. [11:41].
- If the excerpts do not contain the answer, reply only: "This isn't covered in the video." Do not offer a general answer instead.
- Keep the answer short and clear."""


def retrieval(question, collection_name, k=3):
    question_embedding = get_embedding_model().encode(question)
    response = get_qdrant_client().query_points(
        collection_name=collection_name,
        query=question_embedding.tolist(),
        limit=k,
        with_payload=True,
    )
    return [
        {
            "chunk": point.payload["text"],
            "start": point.payload["start"],
            "video_id": point.payload["video_id"],
            "score": point.score,
        }
        for point in response.points
    ]


def generate(question, results):
    # Build the context ourselves: one labelled excerpt per chunk, no scores.
    context = "\n\n".join(
        f"[{format_timestamp(r['start'])}]\n{r['chunk'].strip()}" for r in results
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Transcript excerpts:\n\n{context}\n\nQuestion: {question}"},
    ]

    response = llm_client.chat.completions.create(model=LLM_MODEL, messages=messages)
    return response.choices[0].message.content


def answer(question, collection_name):
    results = retrieval(question, collection_name, k=3)

    if not results or results[0]["score"] < MIN_SCORE:
        return "This isn't covered in the video."

    text = generate(question, results)

    # Our code builds the links, not the model, so they can't be wrong.
    sources = "\n".join(
        f"  [{format_timestamp(r['start'])}] {video_link(r['video_id'], r['start'])}"
        f"  (score {r['score']:.2f})"
        for r in results
    )
    return f"{text}\n\nSources:\n{sources}"


def main():
    parser = argparse.ArgumentParser(description="Ask questions about an ingested collection.")
    parser.add_argument("--collection", required=True, help="Qdrant collection to answer from")
    args = parser.parse_args()

    client = get_qdrant_client()
    if not client.collection_exists(args.collection):
        sys.exit(f"Collection '{args.collection}' doesn't exist. Run ingest.py first.")

    get_embedding_model()  # load it now, so the first question isn't slow
    count = client.count(args.collection).count
    print(f"Ready: {count} chunks in '{args.collection}'. Type 'exit' to quit.")

    while True:
        try:
            question = input("\nAsk a question: ").strip()
        except (EOFError, KeyboardInterrupt):  # Ctrl+D or Ctrl+C
            break

        if not question:  # just pressed Enter
            continue
        if question.lower() in ("exit", "quit"):
            break

        print()
        print(answer(question, args.collection))

    print("\nBye!")


if __name__ == "__main__":
    main()
