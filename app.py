import gradio as gr
import pickle
import faiss
import torch
import numpy as np

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Load saved RAG data
with open("chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

index = faiss.read_index("faiss_index.bin")

# Load embedding model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# Load language model
model_name = "google/flan-t5-base"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

def rag_chatbot(question, history):

    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True
    ).astype("float32")

    distances, indices = index.search(query_embedding, k=3)

    context = "\n\n".join(
        chunks[i] for i in indices[0] if i >= 0
    )

    prompt = f"""
    Answer ONLY using the context.
    If the answer is not available, say:
    Information not found in the uploaded document.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200
        )

    return tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

demo = gr.ChatInterface(
    fn=rag_chatbot,
    title="Deep Learning RAG Chatbot",
    description="Ask questions from Deep Learning with Python."
)

demo.launch()
