# 🤖 Resume & Job Description Matcher AI

A simple AI-powered web app that compares your resume with a job description using **NLP**, **cosine similarity**, and **Gemini (Google's Generative AI)** — then gives you a **match rating** and a **custom cover letter**. Built with Python and Gradio.

## 🚀 Features

- 📄 Upload Resume & JD as PDF
- ✅ Get Match Score (1–10)
- 🧠 Gemini explains why it's a match
- ✉️ Personalized cover letter generated
- 🌐 User-friendly GUI (Gradio-based)

## 🧠 Tech Stack

- **Python**
- **Gradio** for the GUI
- **Google Gemini API** (via `google-generativeai`)
- **Sentence Transformers** (for embeddings)
- **Cosine Similarity** (for matching)
- **NLTK** and **PyPDF** (for preprocessing)

## 📦 Installation

1. Clone the repo or download the files
2. Install dependencies:

```bash
pip install -r requirements.txt

3. To Run the App

python resume_matcher_gui.py

4.Example Output

✅ Cosine Similarity Score: 8.73 / 10

=== Gemini's Analysis ===

The candidate's skills in Python, machine learning, and project experience closely align with the job description...

✉️ Cover Letter:
Dear Hiring Manager,
...

🙋‍♂️ Author
Indra Karan
AI & ML Enthusiast | Python Developer

License
This project is for educational/demo purposes.


