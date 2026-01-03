# AI Job Matcher CLI 🤖

**A Python tool that uses Machine Learning to tell you if your Resume fits the Job Description.**

Finding a job is hard. ATS (Applicant Tracking Systems) filter you out if you don't have the right keywords. This tool helps you "beat" the bot by analyzing your resume against the job post using NLP techniques (TF-IDF & Cosine Similarity).

## 🚀 Features
- **Instant Match Score:** Tells you 0-100% how much your resume matches.
- **Keyword Suggester:** Identifies important words present in the Job Description but missing from your Resume.
- **Privacy First:** Runs locally, your data never leaves your computer.

## 🛠️ How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the tool:
   ```bash
   python src/main.py
   ```
3. Paste your resume text and the job description when asked.

## 🧠 How it works
It uses `scikit-learn` to vectorize the text (convert words to numbers) and calculates the **Cosine Similarity** between the two vectors. It's the same math used by search engines!
