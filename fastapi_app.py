from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
import uvicorn

app = FastAPI()

# Global vector store variable
vector_db = None

class VideoURL(BaseModel):
    url: str

class ChatRequest(BaseModel):
    message: str

@app.post("/process_video")
def process_video(data: VideoURL):
    global vector_db
    try:
        url = data.url
        video_id = url.split("v=")[-1].split("&")[0]
        transcript_list = YouTubeTranscriptApi().list(video_id)
        transcript = transcript_list.find_transcript(["en"]).fetch()
        full_text = " ".join([entry.text for entry in transcript])

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.create_documents([full_text])

        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        vector_db = FAISS.from_documents(chunks, embeddings)

        return {"status": "success", "message": "Video indexed successfully."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat")
def chat(request: ChatRequest):
    global vector_db
    if vector_db is None:
        raise HTTPException(status_code=400, detail="Please process a YouTube URL first.")

    retriever = vector_db.as_retriever()

    template = """Answer based ONLY on the transcript:\nContext: {context}\nQuestion: {question}\nAnswer:"""
    prompt = PromptTemplate.from_template(template)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    def format_docs(retrieved_docs):
        context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])
        return context_text

    parallel_chain = RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough()
    })

    main_chain = parallel_chain | prompt | llm | StrOutputParser()

    answer = main_chain.invoke(request.message)

    return {"answer": answer}

# To run uvicorn server directly if needed
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
