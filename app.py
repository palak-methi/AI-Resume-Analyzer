from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
import os
import fitz
from sentence_transformers import SentenceTransformer, util
from google import genai

# ---------------- CONFIG ----------------
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# ---------------- GEMINI SETUP ----------------
# Paste your Gemini API key directly here
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# ---------------- SIMILARITY MODEL ----------------
model = SentenceTransformer('all-MiniLM-L6-v2')

# ---------------- SKILL VOCAB ----------------
KNOWN_SKILLS = {
    "python", "java", "c++", "javascript",
    "flask", "django", "fastapi",
    "html", "css", "react", "node",
    "sql", "mysql", "postgresql", "mongodb",
    "git", "github",
    "ai", "ml", "machine learning", "deep learning",
    "data analysis",
    "rest", "api", "rest api",
    "web development", "full stack"
}

# ---------------- FUNCTIONS ----------------

def extract_text_pymupdf(pdf_path):
    text = ""

    doc = fitz.open(pdf_path)

    for page in doc:
        text += page.get_text()

    doc.close()

    return text.strip()


def extract_skills_from_text(text):
    text = text.lower()

    found = set()

    for skill in KNOWN_SKILLS:
        if skill in text:
            found.add(skill)

    return found


def get_ai_suggestions(resume_text, job_desc):

    try:
        print("Gemini called")

        prompt = f"""
You are a resume reviewer.

Resume:
{resume_text[:1500]}

Job Description:
{job_desc[:1000]}

Give ONLY 3 short bullet-point suggestions
to improve this resume for the job.
"""

        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt
        )

        print("Gemini Success")

        if response.text:
            return response.text

        return "• No AI suggestions generated."

    except Exception as e:

        print("------ GEMINI ERROR ------")
        print(e)
        print("--------------------------")

        return "• AI feedback unavailable."


# ---------------- ROUTES ----------------

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():

    resume_file = request.files['resume']
    job_desc = request.form['job_description']

    if not resume_file or not job_desc:
        return "Resume file or job description missing.", 400

    # Save uploaded file
    filename = secure_filename(resume_file.filename)

    save_path = os.path.join(
        app.config['UPLOAD_FOLDER'],
        filename
    )

    resume_file.save(save_path)

    # Extract resume text
    resume_text = extract_text_pymupdf(save_path)

    # ---------------- MATCH SCORE ----------------

    embeddings = model.encode(
        [resume_text, job_desc],
        convert_to_tensor=True
    )

    similarity_score = util.pytorch_cos_sim(
        embeddings[0],
        embeddings[1]
    ).item()

    match_score = round(similarity_score * 100, 2)

    if match_score < 0:
        match_score = 0

    if match_score > 100:
        match_score = 100

    # ---------------- SKILL ANALYSIS ----------------

    resume_skills = extract_skills_from_text(resume_text)

    jd_skills = extract_skills_from_text(job_desc)

    matched_skills = sorted(
        resume_skills & jd_skills
    )

    missing_skills = sorted(
        jd_skills - resume_skills
    )

    # ---------------- AI FEEDBACK ----------------

    ai_feedback = get_ai_suggestions(
        resume_text,
        job_desc
    )

    # ---------------- RENDER RESULT ----------------

    return render_template(
        'result.html',
        match_score=match_score,
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        suggestions=ai_feedback.split("\n"),
        resume_path=save_path
    )


# ---------------- RUN APP ----------------

if __name__ == '__main__':
    app.run(debug=True)