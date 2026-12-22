from groq import Groq
import os
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi

video_id="bm_0jH5ve8U"

def chunking(transcript):
    text = ""
    chunks_list=[]
    index=1
    start=0
    for item in transcript:
        if(item.start <= index*60):
            text+=item.text
        else:
            chunks_list.append({
                "chunk":text,
                "start":start
            })
            start = item.start
            
            text=item.text
            index=index+1

    chunks_list.append({
        "chunk":text,
        "start":start
    })
    return chunks_list

ytt_api = YouTubeTranscriptApi()
transcript=ytt_api.fetch(video_id,languages=["en-US"])

with open("test.txt","w",encoding="utf-8") as file:
    for item in chunking(transcript):
        file.write(str(item))
        file.write("\n")