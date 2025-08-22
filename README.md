# resume-jd-matcher
!pip install -q transformers sentence-transformers matplotlib pypdf2 python-docx

import re
import matplotlib.pyplot as plt
from transformers import pipeline
from sentence_transformers import SentenceTransformer, util
import PyPDF2
from docx import Document
import os

# 1. Models
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Text Cleaner
def clean_text(text):
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# 3. Compute match score
def compute_match_score(resume_text, jd_text):
    resume_text = clean_text(resume_text[:1000])
    jd_text = clean_text(jd_text[:1000])

    # Summarize
    resume_summary = summarizer(resume_text, max_length=120, min_length=40, do_sample=False)[0]["summary_text"]
    jd_summary = summarizer(jd_text, max_length=120, min_length=40, do_sample=False)[0]["summary_text"]

    # Embeddings
    resume_emb = embedder.encode(resume_summary, convert_to_tensor=True)
    jd_emb = embedder.encode(jd_summary, convert_to_tensor=True)

    # Cosine similarity
    similarity_score = util.cos_sim(resume_emb, jd_emb).item()
    match_percent = round(similarity_score * 100, 2)
    return match_percent, resume_summary, jd_summary

# 4. Plot pie chart
def plot_match_pie(score):
    labels = ["Matched", "Not Matched"]
    sizes = [score, 100 - score]
    colors = ["#4CAF50", "#FF6F61"]
    explode = (0.05, 0)

    plt.figure(figsize=(6,6))
    plt.pie(sizes, labels=labels, autopct="%1.1f%%", startangle=140, colors=colors, explode=explode)
    plt.title(f"Resume-JD Match Score: {score}%")
    plt.show()

# 5. File reading functions
def read_pdf(filepath):
    with open(filepath, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        text = ""
        for page_num in range(len(reader.pages)):
            text += reader.pages[page_num].extract_text()
    return text

def read_docx(filepath):
    doc = Document(filepath)
    text = ""
    for paragraph in doc.paragraphs:
        text += paragraph.text + "\n"
    return text

def read_file(filepath):
    _, file_extension = os.path.splitext(filepath)
    file_extension = file_extension.lower()

    if file_extension == ".pdf":
        return read_pdf(filepath)
    elif file_extension == ".docx":
        return read_docx(filepath)
    elif file_extension == ".txt":
        with open(filepath, "r", encoding="utf-8", errors='ignore') as f:
            return f.read()
    else:
        raise ValueError(f"Unsupported file type: {file_extension}")

# 6. Load files and run
resume_file = "/content/Keerthi_ai prompt engineer.pdf"  # Replace with your resume file path
jd_file = "/content/Job Description _ AI Promt Engineer.docx"  # Replace with your JD file path

try:
    resume_text = read_file(resume_file)
    jd_text = read_file(jd_file)

    score, resume_summary, jd_summary = compute_match_score(resume_text, jd_text)

    print("Resume Summary:\n", resume_summary)
    print("\nJob Description Summary:\n", jd_summary)
    print(f"\nMatch Percentage: {score}%")

    plot_match_pie(score)

except FileNotFoundError as e:
    print(f"Error: File not found - {e}")
except ValueError as e:
    print(f"Error: {e}")
except Exception as e:
    print(f"An unexpected error occurred: {e}")
