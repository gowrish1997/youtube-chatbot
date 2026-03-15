import gradio as gr
import os
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough,RunnableParallel, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# Global variable to store the processed index
vector_db = None

def process_video(url):
    global vector_db
    try:
        video_id = url.split("v=")[-1].split("&")[0]
        loader = YouTubeTranscriptApi().list(video_id)
        # Fix for the 'subscriptable' error from before
        raw_data = loader.find_transcript(["en"]).fetch()
        full_text = " ".join([entry.text for entry in raw_data])
        
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        
        # FIX: Ensure we create Document objects, not just strings
        chunks = splitter.create_documents([full_text])
        
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        vector_db = FAISS.from_documents(chunks, embeddings)
        return "✅ Video Indexed! You can now ask questions below."
    except Exception as e:
        return f"❌ Error: {str(e)}"


def predict(message, history):
    global vector_db
    if vector_db is None:
        return "Please process a YouTube URL first in the textbox above!"

    # RAG Chain
    retriever = vector_db.as_retriever()
    template = """Answer based ONLY on the transcript:
    Context: {context}
    Question: {question}
    Answer:"""
    
    prompt = PromptTemplate.from_template(template)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    def format_docs(retrieved_docs):
        context_text="\n\n".join([doc.page_content for doc in retrieved_docs ])
        return context_text
    
    chain = (
        RunnableParallel({"context": retriever | RunnableLambda(format_docs), "question": RunnablePassthrough()})

        | prompt | llm | StrOutputParser()
    )
    
    return chain.invoke(message)

# --- Gradio UI Layout ---
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 📺 Chat with YouTube")
    
    with gr.Row():
        url_input = gr.Textbox(label="YouTube URL", placeholder="https://www.youtube.com...")
        status_output = gr.Textbox(label="Status", interactive=False)
    
    process_btn = gr.Button("Index Video", variant="primary")
    
    # Standard Chat Interface
    gr.ChatInterface(fn=predict, examples=["Summarize this video", "What are the key takeaways?"])

    # Link button to function
    process_btn.click(fn=process_video, inputs=url_input, outputs=status_output)

demo.launch()
