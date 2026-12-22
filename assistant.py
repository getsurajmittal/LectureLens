from groq import Groq
import os
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi

video_id="bm_0jH5ve8U"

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

with open("test.txt","w",encoding="utf-8") as file:
    for item in chunking_with_overlap(transcript):
        file.write(str(item))
        file.write("\n")