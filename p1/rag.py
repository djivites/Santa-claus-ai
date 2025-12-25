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

#directory loader
from langchain_community.document_loaders import DirectoryLoader
def build_vectorstore():
    loader = DirectoryLoader("data/", glob="*.txt")
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=60
    )
    chunks = splitter.split_documents(documents)

    embeddings = OllamaEmbeddings(model="llama3")

    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore

vectorstore = build_vectorstore()
FAISS_PATH = "faiss_index"
vectorstore.save_local(FAISS_PATH)