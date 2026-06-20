from flask import Flask, render_template, request
import pdfplumber
from docx import Document
from skills import skills_list
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

app = Flask(__name__)

# Upload folder configuration
UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Create uploads folder if it doesn't exist
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)


# Extract text from PDF
def extract_text_from_pdf(path):
    text = ""

    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text += (page.extract_text() or "") + "\n"

    return text.lower()


# Extract text from DOCX
def extract_doc_text(path):
    doc = Document(path)
    text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
    return text.lower()


# Extract skills from text
def extract_skills(text):
    found_skills = []

    for skill in skills_list:
        if skill.lower() in text:
            found_skills.append(skill)

    return list(set(found_skills))


# Calculate similarity score
def calculate_similarity(resume, jd):
    text = [resume, jd]

    cv = CountVectorizer()
    matrix = cv.fit_transform(text)

    similarity = cosine_similarity(matrix)[0][1]

    return round(similarity * 100, 2)


@app.route("/", methods=["GET", "POST"])
def index():

    result = {}

    if request.method == "POST":

        jd = request.form["job_description"]

        file = request.files.get("resume")

        if not file or file.filename == "":
            return "Please upload a resume."

        filepath = os.path.join(
            app.config["UPLOAD_FOLDER"],
            file.filename
        )

        file.save(filepath)

        # Read resume text
        if file.filename.lower().endswith(".pdf"):
            resume_text = extract_text_from_pdf(filepath)

        elif file.filename.lower().endswith(".docx"):
            resume_text = extract_doc_text(filepath)

        else:
            return "Unsupported file format. Upload PDF or DOCX."

        # Extract skills
        resume_skills = extract_skills(resume_text)
        jd_skills = extract_skills(jd.lower())

        # Missing skills
        missing_skills = list(
            set(jd_skills) - set(resume_skills)
        )

        # Similarity score
        score = calculate_similarity(
            resume_text,
            jd.lower()
        )

        result = {
            "resume_skills": resume_skills,
            "jd_skills": jd_skills,
            "missing_skills": missing_skills,
            "score": score
        }

    return render_template(
        "index.html",
        result=result
    )


if __name__ == "__main__":
    app.run(debug=True)