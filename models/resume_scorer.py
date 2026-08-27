import torch
from transformers import pipeline
from sklearn.metrics.pairwise import cosine_similarity
import re

# Load the pre-trained model
nlp = pipeline(
    'feature-extraction',
    model='distilbert-base-uncased',
    framework='pt',
    truncation=True,
    max_length=512
)


def calculate_similarity(text1, text2):
    # Use the pre-trained model to get feature vectors
    vec1 = nlp(text1)
    vec2 = nlp(text2)

    # Perform average pooling to get fixed-size vectors
    vec1_mean = torch.mean(torch.tensor(vec1), dim=1)
    vec2_mean = torch.mean(torch.tensor(vec2), dim=1)

    # Calculate cosine similarity
    similarity = cosine_similarity(vec1_mean, vec2_mean)[0][0]
    return similarity


def check_resume_structure(resume_text):
    sections = {
        'Contact Information': False,
        'Summary or Objective': False,
        'Skills': False,
        'Experience': False,
        'Education': False,
        'Certifications': False,
        'Projects': False
    }

    if not resume_text:
        return 0, sections

    text = resume_text.strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    # Contact Information
    email_found = re.search(
        r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b',
        text
    )

    phone_found = re.search(
        r'(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)',
        text
    )

    if email_found or phone_found:
        sections['Contact Information'] = True

    # Section headings
    heading_patterns = {
        'Summary or Objective': [
            r'^summary$',
            r'^professional summary$',
            r'^career summary$',
            r'^profile$',
            r'^professional profile$',
            r'^objective$',
            r'^career objective$'
        ],

        'Skills': [
            r'^skills$',
            r'^technical skills$',
            r'^core skills$',
            r'^key skills$',
            r'^technical competencies$',
            r'^skills & competencies$',
            r'^skills and competencies$'
        ],

        'Experience': [
            r'^experience$',
            r'^work experience$',
            r'^professional experience$',
            r'^employment history$',
            r'^work history$',
            r'^internship$',
            r'^internships$'
        ],

        'Education': [
            r'^education$',
            r'^educational background$',
            r'^academic background$',
            r'^academic qualifications$',
            r'^qualifications$'
        ],

        'Certifications': [
            r'^certifications$',
            r'^certificates$',
            r'^professional certifications$',
            r'^licenses & certifications$',
            r'^licenses and certifications$'
        ],

        'Projects': [
            r'^projects$',
            r'^academic projects$',
            r'^personal projects$',
            r'^key projects$',
            r'^project experience$',
            r'^portfolio$'
        ]
    }

    for line in lines:
        normalized_line = re.sub(r'[:\-|]+$', '', line.strip())
        normalized_line = re.sub(r'\s+', ' ', normalized_line).strip().lower()

        if len(normalized_line) > 60:
            continue

        for section, patterns in heading_patterns.items():
            for pattern in patterns:
                if re.fullmatch(pattern, normalized_line):
                    sections[section] = True
                    break

    section_weights = {
        'Contact Information': 25,
        'Skills': 20,
        'Experience': 20,
        'Education': 20,
        'Summary or Objective': 5,
        'Certifications': 5,
        'Projects': 5
    }

    structure_score = sum(
        weight
        for section, weight in section_weights.items()
        if sections[section]
    )

    print(f"DEBUG: Detected sections: {sections}")
    print(f"DEBUG: Structure score: {structure_score}")

    return structure_score, sections


def score_resume(resume_data, job_description_data):
    resume_entities = set(resume_data['entities'])
    job_entities = set(job_description_data['keywords'])

    entity_score = len(resume_entities & job_entities) / len(job_entities) * 100 if job_entities else 0

    skills_score = calculate_similarity(resume_data['skills'], job_description_data['skills']) * 100
    experience_score = calculate_similarity(resume_data['experience'], job_description_data['experience']) * 100
    education_score = calculate_similarity(resume_data['education'], job_description_data['education']) * 100

    structure_score, sections = check_resume_structure(resume_data['full_text'])

    total_score = (
    0.25 * entity_score
    + 0.30 * skills_score
    + 0.20 * experience_score
    + 0.15 * education_score
    + 0.10 * structure_score
)
    return {
        'total_score': round(total_score, 2),
        'entity_score': round(entity_score, 2),
        'skills_score': round(skills_score, 2),
        'experience_score': round(experience_score, 2),
        'education_score': round(education_score, 2),
        'structure_score': round(structure_score, 2),
        'sections': sections
    }


def generate_feedback(resume_data, job_description_data):
    feedback = []

    job_keywords = set(job_description_data.get('keywords', []))

    resume_skills = set(resume_data.get('skills', '').lower().split())
    resume_experience = set(resume_data.get('experience', '').lower().split())
    resume_education = set(resume_data.get('education', '').lower().split())

    missing_skills = job_keywords - resume_skills
    missing_experience = job_keywords - resume_experience
    missing_education = job_keywords - resume_education

    if missing_skills:
        feedback.append(
            "Improve your Skills section by adding relevant skills such as: "
            + ", ".join(list(missing_skills)[:10])
            + "."
        )

    if missing_experience:
        feedback.append(
            "Strengthen your Experience section by highlighting relevant experience such as: "
            + ", ".join(list(missing_experience)[:10])
            + "."
        )

    if missing_education:
        feedback.append(
            "Make your Education section clearer and highlight relevant qualifications such as: "
            + ", ".join(list(missing_education)[:10])
            + "."
        )

    structure_score, sections = check_resume_structure(
        resume_data.get('full_text', '')
    )

    missing_sections = [
        section
        for section, present in sections.items()
        if not present
    ]

    if missing_sections:
        feedback.append(
            "Your resume is missing these sections: "
            + ", ".join(missing_sections)
            + "."
        )

    if not feedback:
        feedback.append(
            "Your resume has good coverage of the required skills, "
            "experience, education, and resume sections."
        )

    return " ".join(feedback)