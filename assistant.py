from groq import Groq
import os
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi
from sentence_transformers import SentenceTransformer
import torch

load_dotenv()
llm_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
LLM_MODEL = "openai/gpt-oss-120b"

embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

video_id = "bm_0jH5ve8U"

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


def chunking_with_overlap(transcript, size=60, overlap=10):
    step = size - overlap  # how far each window moves forward
    last_start = transcript[-1].start
    chunks_list = []

    window_start = 0
    while window_start <= last_start:
        window_end = window_start + size

        # every entry whose start time falls inside this window
        entries = [item for item in transcript
                   if window_start <= item.start < window_end]

        if entries:  # a long silent gap could leave a window empty
            chunks_list.append({
                "chunk": "".join(item.text for item in entries),
                "start": entries[0].start,  # real start of the first entry, for the link
            })

        window_start += step

    return chunks_list


def encoding(chunks):
    content = [item["chunk"] for item in chunks]
    embeddings = embedding_model.encode(content)
    return embeddings


def retrieval(question, chunks, chunks_embeddings, k=3):
    question_embedding = embedding_model.encode(question)
    scores = embedding_model.similarity(question_embedding, chunks_embeddings)
    top_scores, top_indices = torch.topk(scores[0], k=k)

    results = []
    for score, i in zip(top_scores, top_indices):
        chunk = chunks[int(i)]
        results.append({
            "chunk": chunk["chunk"],
            "start": chunk["start"],
            "score": float(score),
        })
    return results


def format_timestamp(seconds):
    """701.091 -> '11:41', 3725 -> '1:02:05'"""
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def video_link(seconds):
    return f"https://www.youtube.com/watch?v={video_id}&t={int(seconds)}s"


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


def answer(question, chunks, chunks_embeddings):
    results = retrieval(question, chunks, chunks_embeddings, k=3)

    if results[0]["score"] < MIN_SCORE:
        return "This isn't covered in the video."

    text = generate(question, results)

    # Our code builds the links, not the model, so they can't be wrong.
    sources = "\n".join(
        f"  [{format_timestamp(r['start'])}] {video_link(r['start'])}  (score {r['score']:.2f})"
        for r in results
    )
    return f"{text}\n\nSources:\n{sources}"


ytt_api = YouTubeTranscriptApi()
transcript = ytt_api.fetch(video_id, languages=["en-US"])

chunks = chunking_with_overlap(transcript)
chunks_embeddings = encoding(chunks)

print(f"Ready: {len(chunks)} chunks from video {video_id}. Type 'exit' to quit.")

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
    print(answer(question, chunks, chunks_embeddings))

print("\nBye!")
