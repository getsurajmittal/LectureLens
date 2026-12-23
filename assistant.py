from groq import Groq
import os
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi
from sentence_transformers import SentenceTransformer
import torch
import json

load_dotenv()
llm_api_key = os.getenv("GROQ_API_KEY")

def ask_llm(questions,chunks,chunks_embeddings):
    client = Groq(api_key=llm_api_key)
    model = "openai/gpt-oss-120b"
    with open("llm_answers.txt","w",encoding="utf-8") as file:
        for question in questions:
            system_prompt=retrieval(question,chunks,chunks_embeddings,k=3)
            system_message = {
                "role":"system",
                "content":f"answer the question based on information only available in {system_prompt}"
            }

            user_message = {
                "role":"user",
                "content":question
            }

            messages = [system_message,user_message]

            answer = client.chat.completions.create(model=model,messages=messages).choices[0].message.content
            file.write(f"{question}\n{answer}\n")

embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

video_id="bm_0jH5ve8U"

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

ytt_api = YouTubeTranscriptApi()
transcript=ytt_api.fetch(video_id,languages=["en-US"])

chunks = chunking_with_overlap(transcript)

chunks_embeddings = encoding(chunks)
# print(chunks_embeddings.shape)

questions = ["what is chunking","how do we know if chunking worked?","how do i bake bread"]

# with open("test1.txt", "w", encoding="utf-8") as file:
#     for question in questions:
#         file.write(f"QUESTION: {question}\n")
#         for result in retrieval(question, chunks, chunks_embeddings):
#             file.write(json.dumps(result) + "\n")
#         file.write("#############\n")

# with open("test.txt","w",encoding="utf-8") as file:
#     for item in chunks:
#         file.write(str(item))
#         file.write("\n")

ask_llm(questions,chunks,chunks_embeddings)