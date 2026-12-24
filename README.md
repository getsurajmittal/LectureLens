# LectureLens

Ask questions about a YouTube playlist and get answers that link to the exact moment in the video where each point is explained.

Paste in a course playlist, then ask something like *"where is chunking explained?"* LectureLens answers using only what the videos say, and every answer comes with clickable timestamp links.

<!-- Add a short terminal recording here, e.g. made with asciinema or peek:
![Demo](docs/demo.gif)
-->

```
Ask a question: what is chunking

Chunking is the process of breaking a knowledge base or text into smaller parts
or pieces so that each piece can be stored in its own array. [3]

Sources:
  [1] Chunking Strategies for RAG | Free AI Engineer Course | 8 Weeks at 11:41  (score 0.58)
      https://www.youtube.com/watch?v=bm_0jH5ve8U&t=701s
  [2] Chunking Strategies for RAG | Free AI Engineer Course | 8 Weeks at 23:20  (score 0.54)
      https://www.youtube.com/watch?v=bm_0jH5ve8U&t=1400s
  [3] Chunking Strategies for RAG | Free AI Engineer Course | 8 Weeks at 4:12  (score 0.54)
      https://www.youtube.com/watch?v=bm_0jH5ve8U&t=252s
```

Tested on a 44-video AI engineering course: 818 chunks from 25 videos ingested in one run.

## How it works

LectureLens is a retrieval-augmented generation (RAG) pipeline split into two scripts: one that runs once per playlist, and one that runs for every question.

```mermaid
flowchart LR
    subgraph ING ["ingest.py (once per playlist)"]
        A[Playlist URL] --> B[List videos<br/>yt-dlp]
        B --> C[Fetch transcripts<br/>youtube-transcript-api]
        C --> D[60s chunks<br/>10s overlap]
        D --> E[Embed<br/>all-MiniLM-L6-v2]
    end
    E --> Q[(Qdrant<br/>one collection<br/>per playlist)]
    subgraph ASK ["assistant.py (every question)"]
        F[Question] --> G[Embed]
        G --> H[Top 3 chunks]
        H --> I[LLM answer<br/>Groq]
        I --> J[Answer + timestamp links]
    end
    Q --> H
```

1. **List the playlist:** `yt-dlp` gets each video's id and title without downloading anything.
2. **Fetch transcripts:** each video's timestamped transcript, preferring English.
3. **Chunk:** the transcript is grouped into 60-second windows that overlap by 10 seconds, so a sentence spoken near a boundary appears whole in at least one chunk.
4. **Embed:** each chunk becomes a 384-number vector, using a small sentence-transformers model that runs locally for free.
5. **Store:** the vectors go into a Qdrant collection, with the text, start time, video id and title stored alongside each one.
6. **Answer:** a question is embedded with the same model, the 3 closest chunks are retrieved, and the LLM answers using only those chunks, citing which one each claim comes from.

## Design decisions

- **One Qdrant collection per playlist.** Each course is kept separate and can be rebuilt or deleted on its own. The trade-off is that you can't search across playlists at once. The alternative would be one collection with a playlist id on every chunk, filtered at search time.
- **Ingestion and answering are separate.** Fetching and embedding hundreds of videos happens once. The assistant only embeds the question, so it starts quickly and never calls YouTube.
- **Re-ingesting never creates duplicates.** Each chunk's id is a UUID derived from its video id and start time, so running ingestion again replaces existing chunks instead of adding copies.
- **Off-topic questions skip the LLM.** If even the best chunk scores below a similarity threshold, the assistant replies "This isn't covered in this playlist" without calling the LLM. This avoids made-up answers and saves API calls.
- **Code builds the links, not the model.** The LLM only cites excerpt numbers like `[2]`. The titles, timestamps and YouTube links come from stored data, so they can't be wrong.
- **A strict prompt keeps answers inside the videos.** Early versions let the model add terms the lecture never mentioned. The system prompt now forbids outside knowledge and fixes the reply for unanswerable questions.
- **One bad video doesn't stop a playlist.** Videos without a usable transcript are skipped and listed at the end with the reason. If YouTube starts blocking requests, ingestion stops instead of skipping the rest of the playlist, and reports how many videos it didn't reach.

## Known limitations

- **YouTube rate limits.** Fetching many transcripts quickly can get your IP temporarily blocked. In testing, this happened after about 30 videos. Ingestion must also run from a personal machine, because YouTube blocks most cloud servers.
- **Re-runs fetch every video again.** Stored videos are replaced rather than duplicated, but they're still re-fetched, which uses up requests.
- **English transcripts only.** Videos that only have transcripts in another language, such as Hindi, are skipped.
- **A small embedding model.** When a topic word appears throughout a video, it can outweigh what the question is actually asking. For example, "what is chunking?" and "how do we know if chunking worked?" retrieve the same top chunk.
- **The similarity threshold is a rough estimate.** It was chosen from a handful of questions, not a proper test set.
- **Terminal only.** There's no web interface yet.

## Running it locally

**You need:** Python 3.12+, [uv](https://docs.astral.sh/uv/), Docker, and a free [Groq API key](https://console.groq.com/).

1. Install the dependencies:
   ```bash
   uv sync
   ```
2. Start Qdrant. Its data is stored in `qdrant_storage/`:
   ```bash
   docker run -d --name qdrant -p 6333:6333 \
     -v "$(pwd)/qdrant_storage:/qdrant/storage" qdrant/qdrant
   ```
3. Create a `.env` file with your Groq key:
   ```
   GROQ_API_KEY=your_key_here
   ```
4. Ingest a playlist. Keep the quotes around the URL:
   ```bash
   uv run python ingest.py "https://www.youtube.com/playlist?list=..." --collection my_course
   ```
5. Ask questions. Type `exit` to quit:
   ```bash
   uv run python assistant.py --collection my_course
   ```

You can browse the stored chunks in Qdrant's dashboard at http://localhost:6333/dashboard.

## Project structure

```
ingest.py                   # playlist → transcripts → chunks → embeddings → Qdrant
assistant.py                # question → retrieval → LLM answer with sources
src/lecturelens/common.py   # shared code: embedding model, Qdrant client, chunk ids, links
```

## Tech stack

Python · Qdrant · sentence-transformers (`all-MiniLM-L6-v2`) · Groq (`gpt-oss-120b`) · yt-dlp · youtube-transcript-api · Docker · uv

## Roadmap

- **Skip already-stored videos** when re-running ingestion, and pause between requests to avoid rate limits.
- **Filter by video**, to ask about one video in a playlist.
- **Web interface:** a FastAPI backend, a Streamlit frontend and Docker Compose.
- **Evaluation:** a test set of about 30 questions to measure retrieval quality, then hybrid search (keyword plus vector) to improve it.
