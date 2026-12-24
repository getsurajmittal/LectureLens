"""Fetch a video's transcript, chunk it, embed the chunks and store them in Qdrant.

Usage: uv run python ingest.py <video_id> --collection <name>
"""
import argparse

from qdrant_client import models
from youtube_transcript_api import YouTubeTranscriptApi

from lecturelens.common import (
    EMBEDDING_SIZE,
    chunk_id,
    get_embedding_model,
    get_qdrant_client,
)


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
    return get_embedding_model().encode(content)


def ensure_collection(client, collection_name):
    """Create the collection only if it doesn't exist yet: never wipe stored data."""
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=EMBEDDING_SIZE, distance=models.Distance.COSINE
            ),
        )
        print(f"Created collection '{collection_name}'")


def store(client, collection_name, video_id, chunks, embeddings):
    points = [
        models.PointStruct(
            id=chunk_id(video_id, chunk["start"]),
            vector=embedding.tolist(),
            payload={
                "text": chunk["chunk"],
                "start": chunk["start"],
                "video_id": video_id,
            },
        )
        for chunk, embedding in zip(chunks, embeddings)
    ]
    client.upsert(collection_name=collection_name, points=points)  # one request for all
    return len(points)


def main():
    parser = argparse.ArgumentParser(description="Store a video's transcript in Qdrant.")
    parser.add_argument("video_id")
    parser.add_argument("--collection", required=True, help="Qdrant collection to store into")
    args = parser.parse_args()

    transcript = YouTubeTranscriptApi().fetch(args.video_id, languages=["en-US"])
    chunks = chunking_with_overlap(transcript)
    embeddings = encoding(chunks)

    client = get_qdrant_client()
    ensure_collection(client, args.collection)
    count = store(client, args.collection, args.video_id, chunks, embeddings)

    total = client.count(args.collection).count
    print(f"Stored {count} chunks from {args.video_id}. '{args.collection}' now has {total} points.")


if __name__ == "__main__":
    main()
