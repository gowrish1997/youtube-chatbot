from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate

from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

load_dotenv() 

video_id = "AKKx1PoNtnM"  # Replace with your YouTube video ID
try:

    transcript_list=YouTubeTranscriptApi().list(video_id)
    transcript=transcript_list.find_transcript(["en"])
    raw_data = transcript.fetch()
    transcript = " ".join([entry.text for entry in raw_data])
    # print(transcript_list)
except TranscriptsDisabled:
    print('no transcript found')

# chunking
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.create_documents([transcript]) 

# emebeddings
embeddings=OpenAIEmbeddings(model="text-embedding-3-small")
vector_store=FAISS.from_documents(chunks,embeddings)

#vector_store.save_local("my_faiss_index") 

#1.retriever
retriever=vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

#2.Augmentation

# define the template

template="""
You are a helpful assistant that answers questions based ONLY on the provided YouTube transcript.
If the answer isn't in the context, say "I don't know."

Context: {context}

Question: {question}

Answer:
"""

prompt=PromptTemplate(
    template=template,
    input_variables=["context", "question"]
)

# 3. generation
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
# result=llm.invoke(final_promt)

# building chain now

parser=StrOutputParser()

def format_docs(retrieved_docs):
    context_text="\n\n".join([doc.page_content for doc in retrieved_docs ])
    return context_text

parallel_chain=RunnableParallel({
"context":retriever | RunnableLambda(format_docs),
"question":RunnablePassthrough()
})

main_chain = parallel_chain | prompt | llm | parser

result=main_chain.invoke("Can you summarize the video")
print(result)





