"""Fetch the transcripts of every video in a YouTube playlist, chunk them,
embed the chunks and store them in a Qdrant collection.

Usage: uv run python ingest.py <playlist_url> --collection <name>
"""
import argparse
import sys
import yt_dlp

from qdrant_client import models
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import CouldNotRetrieveTranscript, RequestBlocked


from lecturelens.common import (
    EMBEDDING_SIZE,
    chunk_id,
    get_embedding_model,
    get_qdrant_client,
)

# Preference order: most English videos use plain "en", some "en-US" or "en-GB".
TRANSCRIPT_LANGUAGES = ["en", "en-US", "en-GB"]


def list_playlist(playlist_url):
    """Return [(video_id, title), ...] for a playlist, without downloading anything."""
    ydl_opts = {
        "extract_flat": True,  # Equivalent to --flat-playlist
        "quiet": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(playlist_url, download=False)
    return [(entry["id"], entry["title"]) for entry in info.get("entries", [])]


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


def store(client, collection_name, video_id, title, chunks, embeddings):
    points = [
        models.PointStruct(
            id=chunk_id(video_id, chunk["start"]),
            vector=embedding.tolist(),
            payload={
                "text": chunk["chunk"],
                "start": chunk["start"],
                "video_id": video_id,
                "title": title,
            },
        )
        for chunk, embedding in zip(chunks, embeddings)
    ]
    client.upsert(collection_name=collection_name, points=points)  # one request for all
    return len(points)


def main():
    parser = argparse.ArgumentParser(description="Store a playlist's transcripts in Qdrant.")
    parser.add_argument("playlist_url")
    parser.add_argument("--collection", required=True, help="Qdrant collection to store into")
    args = parser.parse_args()

    videos = list_playlist(args.playlist_url)
    if not videos:
        sys.exit("No videos found. Is this a playlist URL?")
    print(f"Found {len(videos)} videos in the playlist.")

    client = get_qdrant_client()
    ensure_collection(client, args.collection)

    transcript_api = YouTubeTranscriptApi()
    count = 0
    stored = []
    skipped = []  # (title, reason) for every video we couldn't use

    for n, (video_id, title) in enumerate(videos, start=1):
        progress = f"[{n}/{len(videos)}] {title}"
        try:
            transcript = transcript_api.fetch(video_id, languages=TRANSCRIPT_LANGUAGES)
        except RequestBlocked:
            # YouTube is blocking our IP: every remaining video would fail the
            # same way, so stop instead of "skipping" the rest of the playlist.
            # RequestBlocked is a kind of CouldNotRetrieveTranscript, so it
            # must be caught first.
            print(f"{progress}: YouTube is blocking transcript requests from this IP. Stopping.")
            break
        except CouldNotRetrieveTranscript as error:
            # Only the library's "no usable transcript" errors: no transcript,
            # disabled, private, age-restricted... Our own bugs still crash.
            reason = type(error).__name__
            print(f"{progress}: skipped ({reason})")
            skipped.append((title, reason))
            continue

        if not transcript:  # rare, but chunking would crash on an empty one
            print(f"{progress}: skipped (empty transcript)")
            skipped.append((title, "empty transcript"))
            continue

        chunks = chunking_with_overlap(transcript)
        embeddings = encoding(chunks)
        added = store(client, args.collection, video_id, title, chunks, embeddings)
        count += added
        stored.append(title)
        print(f"{progress}: {added} chunks")

    total = client.count(args.collection).count
    print(f"\nStored {count} chunks from {len(stored)} of {len(videos)} videos. "
          f"'{args.collection}' now has {total} points.")
    if skipped:
        print(f"Skipped {len(skipped)}:")
        for title, reason in skipped:
            print(f"  - {title} ({reason})")
    not_reached = len(videos) - len(stored) - len(skipped)
    if not_reached:
        print(f"{not_reached} videos were not reached because YouTube blocked the requests. "
              "Re-run later: already stored videos are replaced, not duplicated.")
        sys.exit(1)


if __name__ == "__main__":
    main()
