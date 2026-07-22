import streamlit as st
from transformers import pipeline
import fitz  # PyMuPDF
import docx
import pyttsx3

summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6", framework="pt")
qa_model = pipeline("question-answering", model="distilbert-base-cased-distilled-squad", framework="pt")

def extract_text_from_pdf(uploaded_file):
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text

def extract_text_from_docx(uploaded_file):
    doc = docx.Document(uploaded_file)
    return "\n".join([para.text for para in doc.paragraphs if para.text.strip() != ""])

def speak_text(text):
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()


st.set_page_config(page_title="AI Document Reader", layout="wide")
st.title("📄 AI Document Reader")

uploaded_file = st.file_uploader("Upload a document", type=["pdf", "docx", "txt"])

if uploaded_file:
 
    if uploaded_file.type == "application/pdf":
        text = extract_text_from_pdf(uploaded_file)
    elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        text = extract_text_from_docx(uploaded_file)
    else:
        text = uploaded_file.read().decode("utf-8")

    st.subheader(" Extracted Text")
    st.text_area("Document Content", text, height=300)

    task = st.selectbox("Choose what you want to do:", ["Summarize", "Ask a Question"])

    if task == "Summarize":
        if len(text) > 1000:
            st.warning("Long text! Summarizing the first 1000 characters only.")
        summary = summarizer(text[:1000], max_length=150, min_length=40, do_sample=False)[0]['summary_text']
        st.subheader(" Summary")
        st.write(summary)

        if st.button(" Speak Summary"):
            speak_text(summary)

    elif task == "Ask a Question":
        question = st.text_input("Enter your question about the document:")
        if question:
            result = qa_model(question=question, context=text)
            st.subheader(" Answer")
            st.write(result['answer'])

            if st.button(" Speak Answer"):
                speak_text(result['answer'])
