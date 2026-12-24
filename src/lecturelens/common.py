"""Code shared by ingest.py and assistant.py.

Nothing heavy happens at import time: the embedding model and the Qdrant
client are only created the first time a function asks for them.
"""
import uuid
from functools import lru_cache

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

# Both scripts MUST use the same model, or question vectors and chunk
# vectors aren't comparable. Keeping it here guarantees that.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_SIZE = 384  # number of values in each vector this model produces

QDRANT_URL = "http://localhost:6333"


@lru_cache  # load the model once, then reuse it
def get_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


@lru_cache
def get_qdrant_client():
    return QdrantClient(url=QDRANT_URL)


def chunk_id(video_id, start):
    """The same chunk always gets the same id, so re-ingesting a video
    replaces its chunks instead of adding duplicates."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{video_id}:{start}"))


def format_timestamp(seconds):
    """701.091 -> '11:41', 3725 -> '1:02:05'"""
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def video_link(video_id, seconds):
    return f"https://www.youtube.com/watch?v={video_id}&t={int(seconds)}s"
