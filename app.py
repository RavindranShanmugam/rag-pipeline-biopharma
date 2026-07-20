# app.py

import streamlit as st
from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="llama3:latest"
)

st.title("Pharma AI Assistant")

question = st.text_input("Ask a question")

if question:
    response = llm.invoke(question)
    st.write(response.content)
