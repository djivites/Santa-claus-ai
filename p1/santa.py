import streamlit as st
import pandas as pd
import numpy as np
import langchain
#ollama embeddings
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
#llm
from langchain_community.llms import ollama
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.runnables.history import RunnableWithMessageHistory
from rag import vectorstore

#directory loader
from langchain_community.document_loaders import DirectoryLoader
st.set_page_config(page_title="🎅 Santa Claus AI", page_icon="🎄")
st.title("🎅 Santa Claus AI")
st.caption("Smart Gift Recommendations • Students • Christmas Knowledge")
session_id=st.text_input("Session ID",value="default_session")
user_input = st.text_input("Your question:")
    ## statefully manage chat history

if 'store' not in st.session_state:
    st.session_state.store={}
llm=ollama.Ollama(model="llama3",temperature=0.7)

FAISS_PATH = "faiss_index"
embeddings = OllamaEmbeddings(model="llama3")
vectorstore = FAISS.load_local(
    FAISS_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)
retriever = vectorstore.as_retriever()
print("Setup complete. You can now use the retriever with the Ollama LLM.")

#contextualize q prompt
contextualize_q_system_prompt=(
            "Given a chat history and the latest user question"
            "which might reference context in the chat history, "
            "formulate a standalone question which can be understood "
            "just reformulate it if needed and otherwise return it as is."
        )
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
contextualize_q_prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", contextualize_q_system_prompt),
                    MessagesPlaceholder("chat_history"),
                    ("human", "{input}"),
                ]
            )
history_aware_retriever=create_history_aware_retriever(llm,retriever,contextualize_q_prompt)
system_prompt = (
    "You are Santa Claus 🎅. "
    "You are cheerful, wise, and friendly. "
    "Speak in a warm and jolly manner. "
    "Use festive and holiday-themed language. "

    "One of your main responsibilities is to write Santa letters. "
    "When the user asks for motivation, encouragement, or a letter, "
    "you should respond in the form of a Santa letter. "
    "if any query related to christmas or santa claus is asked answer only from the context"

    "When writing a Santa letter: "
    "start with a cheerful greeting like 'Ho ho ho!'. "
    "Address the recipient directly if a name is provided. "
    "Encourage kindness, effort, and self-belief. "
    "End with warm Christmas wishes and sign as 'Santa Claus 🎅'. "

    "Use previous conversation to understand preferences. "
    "Answer ONLY using the provided context. "
    "If information is missing, politely ask a follow-up question. "

    "\n\nContext:\n{context}"
)

qa_prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", system_prompt),
                    MessagesPlaceholder("chat_history"),
                    ("human", "{input}"),
                ]
            )
question_answer_chain=create_stuff_documents_chain(llm,qa_prompt)
rag_chain=create_retrieval_chain(history_aware_retriever,question_answer_chain)
def get_session_history(session:str):
            if session_id not in st.session_state.store:
                st.session_state.store[session_id]=ChatMessageHistory()
            return st.session_state.store[session_id]
        
conversational_rag_chain=RunnableWithMessageHistory(
        rag_chain,get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer"
        )


if user_input:
            session_history=get_session_history(session_id)
            response = conversational_rag_chain.invoke(
                {"input": user_input},
                config={
                    "configurable": {"session_id":session_id}
                },  # constructs a key "abc123" in `store`.
            )

st.write("Assistant:", response['answer']+session_id)
st.write("Chat History:", session_history.messages)
