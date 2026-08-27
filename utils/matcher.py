"""
matcher.py
----------
Core matching engine that computes semantic similarity between
resume and job description using cosine similarity on embeddings.
Also generates actionable resume improvement suggestions.
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from typing import Set, List, Dict, Tuple
from sentence_transformers import SentenceTransformer

from utils.embeddings import generate_embedding
from utils.skill_extractor import get_skill_gaps, get_skill_coverage_score


# ─── Similarity Calculation ───────────────────────────────────────────────────

def compute_cosine_similarity(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
    """
    Compute cosine similarity between two embedding vectors.

    Cosine similarity measures the angle between two vectors in high-dimensional
    space — values close to 1.0 indicate semantic similarity, near 0 indicate
    orthogonality (unrelated), and negative values indicate opposition.

    Args:
        embedding1: First embedding vector (1D numpy array).
        embedding2: Second embedding vector (1D numpy array).

    Returns:
        Cosine similarity as a float in range [-1.0, 1.0].
    """
    # Reshape for sklearn's cosine_similarity (expects 2D arrays)
    e1 = embedding1.reshape(1, -1)
    e2 = embedding2.reshape(1, -1)
    similarity = cosine_similarity(e1, e2)[0][0]
    return float(similarity)


def compute_match_score(
    resume_text: str,
    job_text: str,
    model: SentenceTransformer,
    resume_skills: Set[str] = None,
    job_skills: Set[str] = None,
) -> Dict:
    """
    Compute a comprehensive match score combining semantic similarity
    with skill coverage analysis.

    Scoring Methodology:
    - 70% weight → Semantic cosine similarity (captures overall context, tone, domain)
    - 30% weight → Skill coverage ratio (explicit keyword matching)

    Args:
        resume_text: Full extracted resume text.
        job_text: Job description text.
        model: Loaded SentenceTransformer model.
        resume_skills: Pre-extracted resume skills (optional, for efficiency).
        job_skills: Pre-extracted job skills (optional, for efficiency).

    Returns:
        Dictionary with:
            - semantic_similarity (float, 0–1)
            - skill_coverage (float, 0–1)
            - overall_score (float, 0–100, percentage)
            - resume_embedding (np.ndarray)
            - job_embedding (np.ndarray)
    """
    # Generate embeddings
    resume_embedding = generate_embedding(resume_text, model)
    job_embedding = generate_embedding(job_text, model)

    # Core semantic similarity (range 0 to 1 after clipping)
    raw_similarity = compute_cosine_similarity(resume_embedding, job_embedding)
    semantic_similarity = float(np.clip(raw_similarity, 0.0, 1.0))

    # Skill coverage score
    skill_coverage = 0.0
    if resume_skills is not None and job_skills is not None:
        skill_coverage = get_skill_coverage_score(resume_skills, job_skills)

    # Weighted composite score
    if resume_skills is not None and job_skills is not None and len(job_skills) > 0:
        overall_score = (0.70 * semantic_similarity + 0.30 * skill_coverage) * 100
    else:
        # Fall back to pure semantic if no skills found
        overall_score = semantic_similarity * 100

    return {
        "semantic_similarity": semantic_similarity,
        "skill_coverage": skill_coverage,
        "overall_score": round(overall_score, 1),
        "resume_embedding": resume_embedding,
        "job_embedding": job_embedding,
    }


# ─── Score Interpretation ─────────────────────────────────────────────────────

def interpret_score(score: float) -> Tuple[str, str, str]:
    """
    Convert a numeric match score into a human-readable label, color,
    and descriptive message.

    Args:
        score: Overall match score (0–100).

    Returns:
        Tuple of (label, color_hex, description).
    """
    if score >= 80:
        return (
            "Excellent Match",
            "#10B981",  # emerald green
            "Your profile is a strong fit for this role. "
            "Tailor your cover letter to highlight the key overlapping skills."
        )
    elif score >= 65:
        return (
            "Good Match",
            "#3B82F6",  # blue
            "Solid alignment with the job requirements. "
            "A few targeted additions to your resume could make it stand out."
        )
    elif score >= 50:
        return (
            "Partial Match",
            "#F59E0B",  # amber
            "There is some alignment, but notable skill gaps exist. "
            "Consider upskilling in the missing areas before applying."
        )
    elif score >= 35:
        return (
            "Weak Match",
            "#EF4444",  # red
            "Limited overlap detected. Significant resume or skill updates "
            "would be needed to be competitive for this role."
        )
    else:
        return (
            "Poor Match",
            "#6B7280",  # gray
            "The resume and job description appear to be in different domains. "
            "This role may require a significant career pivot or skills overhaul."
        )


# ─── Suggestion Generator ─────────────────────────────────────────────────────

def generate_suggestions(
    resume_text: str,
    job_text: str,
    matching_skills: Set[str],
    missing_skills: Set[str],
    overall_score: float,
) -> List[Dict[str, str]]:
    """
    Generate actionable resume improvement suggestions based on the gap analysis.

    Each suggestion has a category, priority level, and detailed action.

    Args:
        resume_text: Full resume text.
        job_text: Full job description text.
        matching_skills: Skills present in both resume and job description.
        missing_skills: Skills in job description but absent from resume.
        overall_score: Computed match score (0–100).

    Returns:
        List of suggestion dicts with keys: 'category', 'priority', 'suggestion'.
    """
    suggestions = []
    resume_lower = resume_text.lower()
    job_lower = job_text.lower()

    # ── 1. Missing Critical Skills ───────────────────────────────────────────
    if missing_skills:
        top_missing = sorted(missing_skills)[:8]
        suggestions.append({
            "category": "🎯 Skills Gap",
            "priority": "High",
            "suggestion": (
                f"Add the following skills to your resume if you have experience with them: "
                f"**{', '.join(top_missing)}**. Even basic familiarity is worth mentioning — "
                f"include certifications, personal projects, or coursework."
            )
        })

    # ── 2. Quantify Achievements ────────────────────────────────────────────
    number_pattern = re.search(r'\d+%|\$\d+|\d+ (users|customers|projects|team)', resume_lower)
    if not number_pattern:
        suggestions.append({
            "category": "📊 Impact Quantification",
            "priority": "High",
            "suggestion": (
                "Your resume lacks quantified achievements. Add specific metrics such as: "
                "'Improved model accuracy by 15%', 'Reduced processing time by 40%', or "
                "'Led a team of 5 engineers'. Numbers make accomplishments credible and memorable."
            )
        })

    # ── 3. Action Verbs ──────────────────────────────────────────────────────
    strong_verbs = [
        "developed", "engineered", "architected", "implemented", "deployed",
        "optimized", "designed", "led", "delivered", "built", "automated",
        "scaled", "reduced", "improved", "launched", "created", "managed"
    ]
    verb_count = sum(1 for v in strong_verbs if v in resume_lower)
    if verb_count < 4:
        suggestions.append({
            "category": "✍️ Language Strength",
            "priority": "Medium",
            "suggestion": (
                "Use more powerful action verbs to open each bullet point. "
                "Replace passive phrases like 'responsible for' or 'worked on' with strong verbs: "
                "**Engineered, Architected, Optimized, Deployed, Scaled, Automated**."
            )
        })

    # ── 4. Keywords Alignment ────────────────────────────────────────────────
    if overall_score < 65:
        suggestions.append({
            "category": "🔍 Keyword Optimization",
            "priority": "High",
            "suggestion": (
                "Your resume's language may not align well with this job description. "
                "Mirror the exact terminology used in the job posting (e.g., if they say 'MLOps' "
                "instead of 'model deployment', use their term). ATS systems and recruiters "
                "scan for exact keyword matches."
            )
        })

    # ── 5. Summary / Objective Section ──────────────────────────────────────
    has_summary = any(kw in resume_lower for kw in ["summary", "objective", "profile", "about me"])
    if not has_summary:
        suggestions.append({
            "category": "📝 Professional Summary",
            "priority": "Medium",
            "suggestion": (
                "Add a 3–4 sentence professional summary at the top of your resume. "
                "Tailor it specifically to this role — mention your years of experience, "
                "top 2–3 relevant skills, and what value you bring. This is the first thing "
                "recruiters read."
            )
        })

    # ── 6. Education & Certifications ───────────────────────────────────────
    cert_keywords_in_jd = any(kw in job_lower for kw in [
        "certification", "certified", "degree", "bachelor", "master", "phd"
    ])
    has_education = any(kw in resume_lower for kw in [
        "bachelor", "master", "phd", "degree", "b.tech", "b.e", "m.tech",
        "university", "college", "certification", "certified"
    ])
    if cert_keywords_in_jd and not has_education:
        suggestions.append({
            "category": "🎓 Education & Certifications",
            "priority": "Medium",
            "suggestion": (
                "The job description mentions educational requirements or certifications. "
                "Ensure your Education section is clearly formatted. Add relevant certifications "
                "(AWS, Google Cloud, Coursera, etc.) if you have them — even in-progress ones."
            )
        })

    # ── 7. Projects Section ──────────────────────────────────────────────────
    has_projects = any(kw in resume_lower for kw in ["project", "github", "portfolio", "built"])
    if not has_projects:
        suggestions.append({
            "category": "🛠️ Projects Portfolio",
            "priority": "Medium",
            "suggestion": (
                "Add a Projects section showcasing 2–3 relevant personal or academic projects. "
                "Include the tech stack used, problem solved, and a GitHub link if available. "
                "Projects demonstrate practical skills beyond job experience."
            )
        })

    # ── 8. ATS Formatting Tips ───────────────────────────────────────────────
    suggestions.append({
        "category": "⚙️ ATS Compatibility",
        "priority": "Low",
        "suggestion": (
            "Ensure your resume is ATS-friendly: use a single-column layout, standard section "
            "headers (Experience, Education, Skills), avoid tables/graphics/columns, and save "
            "as PDF or plain .docx. Many companies filter resumes automatically before a "
            "human reviewer ever sees them."
        )
    })

    # ── 9. Matching Skills — Highlight More ─────────────────────────────────
    if matching_skills and len(matching_skills) >= 3:
        top_matching = sorted(matching_skills)[:5]
        suggestions.append({
            "category": "✅ Leverage Your Strengths",
            "priority": "Low",
            "suggestion": (
                f"You already match on key skills: **{', '.join(top_matching)}**. "
                f"Make sure these appear prominently in your resume summary, skills section, "
                f"AND in relevant experience bullet points — not just listed once."
            )
        })

    return suggestions


# ─── Import needed for suggestions ───────────────────────────────────────────
import re
