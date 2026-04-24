"""
Job Matching Engine

Accepts a job description, performs hybrid search (semantic + keyword),
scores and ranks candidates, filters by must-have requirements,
and returns structured JSON output with match reasoning.
"""

import os
import re
import json
import time
from collections import defaultdict
from resume_rag import ResumeRAG


def load_job_description(source):
    """
    Load a job description from a file path or use it directly as text.

    Args:
        source: Either a file path (.txt) or raw job description text.

    Returns:
        Job description as a string.
    """
    if os.path.isfile(source):
        with open(source, "r", encoding="utf-8") as f:
            return f.read()
    return source


def parse_required_skills(jd_text):
    """
    Extract required skills and keywords from a job description.
    Looks in the Requirements and Nice to Have sections for
    specific technologies and tools mentioned.

    Args:
        jd_text: Full job description text.

    Returns:
        Dict with 'required' and 'preferred' skill lists.
    """
    # Common tech keywords to look for in job descriptions
    tech_keywords = [
        "Python", "Java", "JavaScript", "TypeScript", "C\\+\\+", "C#", "Go",
        "Rust", "Ruby", "Swift", "Kotlin", "Scala", "R", "SQL", "Bash",
        "React", "Angular", "Vue", "Node\\.js", "Django", "Flask", "FastAPI",
        "Spring Boot", "Express",
        "TensorFlow", "PyTorch", "Scikit-learn", "Pandas", "NumPy", "Spark",
        "Keras", "OpenCV", "spaCy", "Hugging Face", "BERT", "GPT",
        "AWS", "Azure", "GCP", "Docker", "Kubernetes", "Terraform",
        "Jenkins", "GitHub Actions", "GitLab CI", "Ansible",
        "PostgreSQL", "MySQL", "MongoDB", "Redis", "Kafka", "RabbitMQ",
        "Snowflake", "Redshift", "BigQuery", "DynamoDB",
        "Airflow", "dbt", "MLflow", "Kubeflow", "SageMaker",
        "REST API", "GraphQL", "Microservices", "CI/CD",
        "NLP", "Computer Vision", "Machine Learning", "Deep Learning",
        "Prometheus", "Grafana", "Splunk", "Datadog",
        "Selenium", "Cypress", "Jest", "JUnit",
        "Figma", "Tableau", "Power BI",
        "Agile", "Scrum", "JIRA",
    ]

    found_skills = set()
    for keyword in tech_keywords:
        if re.search(r"\b" + keyword + r"\b", jd_text, re.IGNORECASE):
            # Store the clean version without regex escapes
            clean = keyword.replace("\\+", "+").replace("\\.", ".")
            found_skills.add(clean)

    # Split into required vs preferred based on section context
    lines = jd_text.split("\n")
    required = set()
    preferred = set()
    current_section = "general"

    for line in lines:
        lower = line.lower().strip()
        if "requirement" in lower or "must have" in lower or "qualifications" in lower:
            current_section = "required"
        elif "nice to have" in lower or "preferred" in lower or "bonus" in lower:
            current_section = "preferred"
        elif "responsibilit" in lower or "about" in lower:
            current_section = "general"

        for skill in found_skills:
            pattern = r"\b" + re.escape(skill) + r"\b"
            if re.search(pattern, line, re.IGNORECASE):
                if current_section == "required":
                    required.add(skill)
                elif current_section == "preferred":
                    preferred.add(skill)

    # Skills found but not categorized go to required by default
    uncategorized = found_skills - required - preferred
    required.update(uncategorized)

    return {
        "required": list(required),
        "preferred": list(preferred),
    }


def parse_min_experience(jd_text):
    """
    Extract minimum years of experience from the job description.

    Args:
        jd_text: Full job description text.

    Returns:
        Minimum years required as an integer, or 0 if not found.
    """
    patterns = [
        r"(\d+)\+?\s*years?\s*of\s*experience",
        r"(\d+)\+?\s*years?\s*(?:in|of)\s*(?:software|development|engineering|data)",
        r"minimum\s*(?:of\s*)?(\d+)\s*years?",
    ]
    for pattern in patterns:
        match = re.search(pattern, jd_text, re.IGNORECASE)
        if match:
            return int(match.group(1))
    return 0


def compute_keyword_score(candidate_skills_str, required_skills, preferred_skills):
    """
    Calculate a keyword-based match score by checking how many
    required and preferred skills the candidate has.

    Args:
        candidate_skills_str: Comma-separated skills string from metadata.
        required_skills: List of required skill strings.
        preferred_skills: List of preferred skill strings.

    Returns:
        Tuple of (score 0-100, list of matched skills, list of missing required).
    """
    candidate_lower = candidate_skills_str.lower()
    matched = []
    missing_required = []

    # Check required skills (weighted more heavily)
    required_matches = 0
    for skill in required_skills:
        if skill.lower() in candidate_lower:
            required_matches += 1
            matched.append(skill)
        else:
            missing_required.append(skill)

    # Check preferred skills
    preferred_matches = 0
    for skill in preferred_skills:
        if skill.lower() in candidate_lower:
            preferred_matches += 1
            matched.append(skill)

    # Calculate score: required skills worth 70%, preferred worth 30%
    req_score = 0
    if required_skills:
        req_score = (required_matches / len(required_skills)) * 70

    pref_score = 0
    if preferred_skills:
        pref_score = (preferred_matches / len(preferred_skills)) * 30

    total = req_score + pref_score
    return total, matched, missing_required


def build_reasoning(candidate_name, semantic_score, keyword_score,
                    matched_skills, missing_required, experience_years,
                    min_experience, matched_sections):
    """
    Generate a human-readable explanation of why a candidate matched.

    Args:
        candidate_name: Name of the candidate.
        semantic_score: Semantic similarity score (0-100).
        keyword_score: Keyword match score (0-100).
        matched_skills: List of skills that matched.
        missing_required: List of required skills not found.
        experience_years: Candidate's years of experience.
        min_experience: Minimum required experience from JD.
        matched_sections: List of resume sections that contributed to the match.

    Returns:
        Reasoning string.
    """
    parts = []

    # Experience assessment
    if min_experience > 0:
        if experience_years >= min_experience:
            parts.append(
                f"Meets experience requirement with {experience_years} years "
                f"(minimum {min_experience} required)."
            )
        else:
            parts.append(
                f"Has {experience_years} years of experience, below the "
                f"{min_experience}-year requirement."
            )

    # Skills assessment
    if matched_skills:
        parts.append(f"Matching skills: {', '.join(matched_skills[:8])}.")

    if missing_required:
        parts.append(
            f"Missing required skills: {', '.join(missing_required[:5])}."
        )

    # Section relevance
    unique_sections = list(set(matched_sections))
    if unique_sections:
        parts.append(
            f"Relevant resume sections: {', '.join(unique_sections)}."
        )

    # Overall assessment
    combined = (semantic_score * 0.6) + (keyword_score * 0.4)
    if combined >= 75:
        parts.append("Strong overall match based on both skills and experience profile.")
    elif combined >= 50:
        parts.append("Moderate match with relevant background in several areas.")
    else:
        parts.append("Partial match; some relevant experience but gaps in key areas.")

    return " ".join(parts)


class JobMatcher:
    """
    Matches job descriptions against the resume vector database using
    hybrid search (semantic + keyword), scoring, and filtering.
    """

    def __init__(self, db_path="./chroma_db", model_name="all-MiniLM-L6-v2"):
        """
        Initialize the matcher by loading the existing RAG system.

        Args:
            db_path: Path to the ChromaDB database.
            model_name: Embedding model name (must match what was used to build the DB).
        """
        self.rag = ResumeRAG(db_path=db_path, model_name=model_name)

    def match(self, job_description_source, top_k=10, min_score=0,
              filter_experience=True):
        """
        Match a job description against stored resumes.

        Args:
            job_description_source: File path or raw text of the job description.
            top_k: Number of top candidates to return.
            min_score: Minimum match score threshold (0-100).
            filter_experience: Whether to penalize candidates below min experience.

        Returns:
            Dict with job_description, parsed requirements, and top_matches list.
        """
        start_time = time.time()

        # Load and parse the job description
        jd_text = load_job_description(job_description_source)
        parsed_skills = parse_required_skills(jd_text)
        min_experience = parse_min_experience(jd_text)

        required_skills = parsed_skills["required"]
        preferred_skills = parsed_skills["preferred"]

        # Step 1: Semantic search — retrieve more than top_k to allow for
        # re-ranking after hybrid scoring
        fetch_count = min(top_k * 5, self.rag.collection.count())
        semantic_results = self.rag.query(jd_text, n_results=fetch_count)

        # Step 2: Aggregate results by candidate
        # Multiple chunks from the same resume may appear in results
        candidates = defaultdict(lambda: {
            "semantic_scores": [],
            "matched_sections": [],
            "excerpts": [],
            "metadata": None,
        })

        documents = semantic_results["documents"][0]
        metadatas = semantic_results["metadatas"][0]
        distances = semantic_results["distances"][0]

        for doc, meta, dist in zip(documents, metadatas, distances):
            name = meta["candidate_name"]
            similarity = 1 - dist  # Convert distance to similarity
            candidates[name]["semantic_scores"].append(similarity)
            candidates[name]["matched_sections"].append(meta["section"])
            candidates[name]["excerpts"].append({
                "section": meta["section"],
                "text": doc[:200],
                "similarity": round(similarity, 4),
            })
            if candidates[name]["metadata"] is None:
                candidates[name]["metadata"] = meta

        # Step 3: Compute hybrid scores for each candidate
        scored_candidates = []

        for name, data in candidates.items():
            meta = data["metadata"]

            # Semantic score: use the best chunk similarity, scaled to 0-100
            best_semantic = max(data["semantic_scores"])
            avg_semantic = sum(data["semantic_scores"]) / len(data["semantic_scores"])
            # Weighted: 70% best chunk, 30% average across chunks
            semantic_score = ((best_semantic * 0.7) + (avg_semantic * 0.3)) * 100

            # Keyword score from skills matching
            skills_str = meta.get("skills", "")
            keyword_score, matched_skills, missing_required = compute_keyword_score(
                skills_str, required_skills, preferred_skills
            )

            # Combined score: 60% semantic, 40% keyword
            combined_score = (semantic_score * 0.6) + (keyword_score * 0.4)

            # Experience penalty/bonus
            exp_years = meta.get("experience_years", 0)
            if filter_experience and min_experience > 0:
                if exp_years >= min_experience:
                    # Small bonus for meeting experience requirement
                    combined_score = min(100, combined_score + 5)
                else:
                    # Penalty proportional to the gap
                    gap = min_experience - exp_years
                    combined_score = max(0, combined_score - (gap * 3))

            # Round to integer
            final_score = round(min(100, max(0, combined_score)))

            # Pick the top excerpts (most relevant chunks)
            sorted_excerpts = sorted(
                data["excerpts"],
                key=lambda x: x["similarity"],
                reverse=True,
            )
            top_excerpts = [e["text"] for e in sorted_excerpts[:3]]

            # Build reasoning
            reasoning = build_reasoning(
                name, semantic_score, keyword_score,
                matched_skills, missing_required,
                exp_years, min_experience,
                data["matched_sections"],
            )

            scored_candidates.append({
                "candidate_name": name,
                "resume_path": meta.get("resume_path", ""),
                "match_score": final_score,
                "matched_skills": matched_skills,
                "missing_required_skills": missing_required,
                "experience_years": exp_years,
                "relevant_excerpts": top_excerpts,
                "reasoning": reasoning,
            })

        # Step 4: Sort by score and take top K
        scored_candidates.sort(key=lambda x: x["match_score"], reverse=True)

        # Apply minimum score filter
        if min_score > 0:
            scored_candidates = [c for c in scored_candidates if c["match_score"] >= min_score]

        top_matches = scored_candidates[:top_k]

        elapsed = time.time() - start_time

        # Build the output in the required format
        output = {
            "job_description": jd_text[:500] + ("..." if len(jd_text) > 500 else ""),
            "parsed_requirements": {
                "required_skills": required_skills,
                "preferred_skills": preferred_skills,
                "min_experience_years": min_experience,
            },
            "top_matches": top_matches,
            "search_metadata": {
                "total_candidates_evaluated": len(candidates),
                "results_returned": len(top_matches),
                "query_time_seconds": round(elapsed, 3),
            },
        }

        return output


def print_results(results):
    """
    Pretty-print match results to the console.

    Args:
        results: Output dict from JobMatcher.match().
    """
    print("=" * 70)
    print("JOB MATCHING RESULTS")
    print("=" * 70)

    reqs = results["parsed_requirements"]
    print(f"\nRequired Skills: {', '.join(reqs['required_skills'][:10])}")
    print(f"Preferred Skills: {', '.join(reqs['preferred_skills'][:10])}")
    print(f"Min Experience: {reqs['min_experience_years']} years")
    print(f"\nCandidates Evaluated: {results['search_metadata']['total_candidates_evaluated']}")
    print(f"Query Time: {results['search_metadata']['query_time_seconds']}s")

    print(f"\n{'─' * 70}")
    print(f"TOP {len(results['top_matches'])} MATCHES")
    print(f"{'─' * 70}")

    for i, match in enumerate(results["top_matches"], 1):
        print(f"\n  #{i}  {match['candidate_name']}")
        print(f"      Score: {match['match_score']}/100")
        print(f"      Experience: {match['experience_years']} years")
        print(f"      Matched Skills: {', '.join(match['matched_skills'][:6])}")
        if match["missing_required_skills"]:
            print(f"      Missing: {', '.join(match['missing_required_skills'][:4])}")
        print(f"      Reasoning: {match['reasoning'][:150]}...")
        print()


def run_all_jobs(matcher, jd_dir="job_descriptions", top_k=5):
    """
    Run matching for all job descriptions in a directory.
    Used for batch processing and testing.
    """
    jd_files = sorted([
        os.path.join(jd_dir, f)
        for f in os.listdir(jd_dir)
        if f.endswith(".txt")
    ])

    for jd_file in jd_files:
        print(f"\n{'#' * 70}")
        print(f"  JOB: {os.path.basename(jd_file)}")
        print(f"{'#' * 70}")

        results = matcher.match(jd_file, top_k=top_k)
        print_results(results)

        output_name = os.path.basename(jd_file).replace(".txt", "_results.json")
        output_path = os.path.join("results", output_name)
        os.makedirs("results", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"  Results saved to: {output_path}")


if __name__ == "__main__":
    matcher = JobMatcher()

    jd_dir = "job_descriptions"
    jd_files = sorted([
        f for f in os.listdir(jd_dir) if f.endswith(".txt")
    ])

    while True:
        print("\n" + "=" * 60)
        print("  RESUME MATCHING ENGINE")
        print("=" * 60)
        print("\nAvailable job descriptions:")
        for i, f in enumerate(jd_files, 1):
            print(f"  {i}. {f}")
        print(f"  {len(jd_files) + 1}. Paste a custom job description")
        print(f"  {len(jd_files) + 2}. Run all job descriptions (batch)")
        print(f"  0. Exit")

        choice = input("\nSelect an option: ").strip()

        if choice == "0":
            print("Exiting.")
            break

        # Batch mode
        if choice == str(len(jd_files) + 2):
            run_all_jobs(matcher, jd_dir)
            continue

        # Custom JD input
        if choice == str(len(jd_files) + 1):
            print("\nPaste your job description below.")
            print("Type 'END' on a new line when done:\n")
            lines = []
            while True:
                line = input()
                if line.strip().upper() == "END":
                    break
                lines.append(line)
            jd_text = "\n".join(lines)

            if not jd_text.strip():
                print("Empty input, skipping.")
                continue

            top_k = input("How many top candidates? (default 10): ").strip()
            top_k = int(top_k) if top_k.isdigit() else 10

            results = matcher.match(jd_text, top_k=top_k)
            print_results(results)

            save = input("Save results to JSON? (y/n): ").strip().lower()
            if save == "y":
                os.makedirs("results", exist_ok=True)
                output_path = os.path.join("results", "custom_jd_results.json")
                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=2, ensure_ascii=False)
                print(f"Results saved to: {output_path}")
            continue

        # Select from existing JDs
        if choice.isdigit() and 1 <= int(choice) <= len(jd_files):
            selected = jd_files[int(choice) - 1]
            jd_path = os.path.join(jd_dir, selected)

            top_k = input("How many top candidates? (default 10): ").strip()
            top_k = int(top_k) if top_k.isdigit() else 10

            results = matcher.match(jd_path, top_k=top_k)
            print_results(results)

            save = input("Save results to JSON? (y/n): ").strip().lower()
            if save == "y":
                os.makedirs("results", exist_ok=True)
                output_name = selected.replace(".txt", "_results.json")
                output_path = os.path.join("results", output_name)
                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=2, ensure_ascii=False)
                print(f"Results saved to: {output_path}")
            continue

        print("Invalid option, try again.")
