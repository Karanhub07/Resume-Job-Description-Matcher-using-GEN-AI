import gradio as gr
import os
import re
import nltk
import numpy as np
from pypdf import PdfReader
from nltk.tokenize import RegexpTokenizer
from nltk.corpus import stopwords
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import google.generativeai as genai

# Download NLTK data
nltk.download('punkt')
nltk.download('stopwords')

# Configure Gemini API
os.environ["GOOGLE_API_KEY"] = "AIzaSyDiI8R7nmO3zsYfQb30al3qdKpD-3pGq08"
genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
gemini_model = genai.GenerativeModel("gemini-1.5-flash")

# Load sentence transformer model
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# Helper: extract text from PDF
def extract_text_from_pdf(file):
    reader = PdfReader(file)
    return "\n".join(page.extract_text() for page in reader.pages if page.extract_text())

# Helper: preprocess text
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokenizer = RegexpTokenizer(r'\w+')
    tokens = tokenizer.tokenize(text)
    stop_words = set(stopwords.words('english'))
    return [word for word in tokens if word not in stop_words]

# Main logic
def match_resume_to_job(resume_file, jobdesc_file):
    try:
        # Extract text
        resume_text = extract_text_from_pdf(resume_file.name)
        jobdesc_text = extract_text_from_pdf(jobdesc_file.name)

        # Preprocess
        cleaned_resume = preprocess_text(resume_text)
        cleaned_jobdesc = preprocess_text(jobdesc_text)
        resume_str = " ".join(cleaned_resume)
        jobdesc_str = " ".join(cleaned_jobdesc)

        # Embedding + similarity
        resume_embedding = embedding_model.encode([resume_str])[0]
        jobdesc_embedding = embedding_model.encode([jobdesc_str])[0]
        similarity_score = cosine_similarity([resume_embedding], [jobdesc_embedding])[0][0]
        match_score = round(similarity_score * 10, 2)

        # Prompt for Gemini
        prompt = f"""
        You are a professional recruiter.

        Here is a candidate's resume:
        {resume_str[:1000]}

        Here is the job description:
        {jobdesc_str[:1000]}

        The cosine similarity score between resume and JD is: {match_score} / 10.

        Please:
        1. Briefly explain whether the resume is a good match for the job and why.
        2. Optionally generate a short, personalized cover letter for this role.
        """

        gemini_response = gemini_model.generate_content(prompt)

        result = f"""
        ✅ **Cosine Similarity Score:** {match_score} / 10\n\n
        === Gemini's Analysis ===\n\n{gemini_response.text.strip()}
        """
        return result

    except Exception as e:
        return f"❌ Error: {str(e)}"

# Gradio Interface
demo = gr.Interface(
    fn=match_resume_to_job,
    inputs=[
        gr.File(label="Upload Your Resume (PDF)", type="filepath"),
        gr.File(label="Upload Job Description (PDF)", type="filepath")
    ],
    outputs=gr.Markdown(label="Match Report"),
    title="Resume & Job Description Matcher",
    description="Upload your resume and job description PDFs to get a match score, analysis, and a personalized cover letter."
)

demo.launch()
