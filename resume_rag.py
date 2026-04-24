"""
Resume RAG System - Document Processing Pipeline

Handles loading PDF resumes, chunking them by section, generating embeddings,
extracting metadata, and storing everything in a ChromaDB vector database.
"""

import os
import re
import time
import pdfplumber
import chromadb
from sentence_transformers import SentenceTransformer


# Section headers commonly found in resumes
SECTION_PATTERNS = [
    r"(?i)^(professional\s+summary|summary|profile|objective|about\s+me)",
    r"(?i)^(skills|technical\s+skills|core\s+competencies|key\s+skills)",
    r"(?i)^(work\s+experience|experience|employment\s+history|professional\s+experience)",
    r"(?i)^(education|academic\s+background|qualifications)",
    r"(?i)^(certifications?|licenses?|credentials)",
    r"(?i)^(projects|personal\s+projects|key\s+projects)",
    r"(?i)^(publications?|research)",
    r"(?i)^(awards?|honors?|achievements?)",
    r"(?i)^(volunteer|community|extracurricular)",
    r"(?i)^(languages?|interests?|hobbies)",
]


def load_pdf(file_path):
    """
    Extract text content from a PDF file using pdfplumber.

    Args:
        file_path: Path to the PDF file.

    Returns:
        Extracted text as a single string.
    """
    text_parts = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts)


def identify_section(line):
    """
    Check if a line matches any known resume section header.

    Args:
        line: A single line of text from the resume.

    Returns:
        Normalized section name if matched, None otherwise.
    """
    cleaned = line.strip()
    if not cleaned or len(cleaned) > 60:
        return None

    for pattern in SECTION_PATTERNS:
        if re.match(pattern, cleaned):
            normalized = cleaned.lower().strip()
            # Map variations to standard names
            if "summary" in normalized or "profile" in normalized or "objective" in normalized or "about" in normalized:
                return "Summary"
            elif "skill" in normalized or "competenc" in normalized:
                return "Skills"
            elif "experience" in normalized or "employment" in normalized:
                return "Experience"
            elif "education" in normalized or "academic" in normalized or "qualification" in normalized:
                return "Education"
            elif "certif" in normalized or "licens" in normalized or "credential" in normalized:
                return "Certifications"
            elif "project" in normalized:
                return "Projects"
            elif "publicat" in normalized or "research" in normalized:
                return "Publications"
            elif "award" in normalized or "honor" in normalized or "achievement" in normalized:
                return "Awards"
            else:
                return cleaned.title()
    return None


def chunk_resume(text, file_path):
    """
    Split resume text into meaningful chunks based on section headers.
    Each chunk preserves the section context it belongs to.

    Args:
        text: Full resume text.
        file_path: Path to the source file (used in chunk metadata).

    Returns:
        List of dicts, each with 'text', 'section', and 'source' keys.
    """
    lines = text.split("\n")
    chunks = []
    current_section = "Header"
    current_lines = []

    for line in lines:
        section = identify_section(line)
        if section and section != current_section:
            # Save the previous section as a chunk
            content = "\n".join(current_lines).strip()
            if content and len(content) > 20:
                chunks.append({
                    "text": content,
                    "section": current_section,
                    "source": file_path,
                })
            current_section = section
            current_lines = [line]
        else:
            current_lines.append(line)

    # Don't forget the last section
    content = "\n".join(current_lines).strip()
    if content and len(content) > 20:
        chunks.append({
            "text": content,
            "section": current_section,
            "source": file_path,
        })

    # If chunking produced nothing useful, treat the whole text as one chunk
    if not chunks and text.strip():
        chunks.append({
            "text": text.strip(),
            "section": "Full Resume",
            "source": file_path,
        })

    return chunks


def extract_name(text):
    """
    Extract candidate name from the resume text.
    Assumes the name appears in the first few lines.

    Args:
        text: Full resume text.

    Returns:
        Extracted name string.
    """
    lines = text.strip().split("\n")
    for line in lines[:5]:
        cleaned = line.strip()
        # Skip empty lines and lines that look like contact info
        if not cleaned:
            continue
        if "@" in cleaned or "+" in cleaned or "http" in cleaned.lower():
            continue
        # A name line is typically short and contains mostly letters
        if len(cleaned) < 50 and re.match(r"^[A-Za-z\s\.\-']+$", cleaned):
            return cleaned
    return "Unknown"


def extract_skills(text):
    """
    Extract skills from the resume text by finding the Skills section
    and parsing the comma/bullet-separated list.

    Args:
        text: Full resume text.

    Returns:
        List of skill strings.
    """
    skills = []
    lines = text.split("\n")
    in_skills = False

    for line in lines:
        section = identify_section(line)
        if section == "Skills":
            in_skills = True
            continue
        elif section and section != "Skills":
            in_skills = False
            continue

        if in_skills:
            cleaned = line.strip()
            if not cleaned:
                continue
            # Skills are usually comma-separated or bullet-separated
            parts = re.split(r"[,\|;]", cleaned)
            for part in parts:
                skill = part.strip().strip("-").strip("•").strip()
                if skill and len(skill) < 40:
                    skills.append(skill)

    return skills


def extract_experience_years(text):
    """
    Estimate total years of experience from the resume text.
    Looks for explicit mentions like '7 years of experience' or
    calculates from work history date ranges.

    Args:
        text: Full resume text.

    Returns:
        Estimated years of experience as an integer.
    """
    # First try to find explicit mentions
    patterns = [
        r"(\d+)\+?\s*years?\s*of\s*experience",
        r"(\d+)\+?\s*years?\s*(?:in|of)\s*(?:software|development|engineering)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return int(match.group(1))

    # Fall back to calculating from date ranges in experience section
    year_pattern = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+(\d{4})"
    years_found = [int(y) for y in re.findall(year_pattern, text)]

    if len(years_found) >= 2:
        return max(years_found) - min(years_found)

    # Check for just year ranges like "2018 - 2023"
    year_only = re.findall(r"20[12]\d", text)
    if len(year_only) >= 2:
        years_int = [int(y) for y in year_only]
        return max(years_int) - min(years_int)

    return 0


def extract_education(text):
    """
    Extract education details from the resume text.

    Args:
        text: Full resume text.

    Returns:
        List of education strings (degree + institution).
    """
    education = []
    lines = text.split("\n")
    in_education = False

    for line in lines:
        section = identify_section(line)
        if section == "Education":
            in_education = True
            continue
        elif section and section != "Education":
            in_education = False
            continue

        if in_education:
            cleaned = line.strip()
            if not cleaned:
                continue
            # Look for degree-like patterns
            degree_patterns = [
                r"(?i)(B\.?S\.?|M\.?S\.?|Ph\.?D\.?|MBA|B\.?A\.?|M\.?A\.?|B\.?Tech)",
            ]
            for pattern in degree_patterns:
                if re.search(pattern, cleaned):
                    education.append(cleaned)
                    break

    return education


def extract_metadata(text, file_path):
    """
    Extract structured metadata fields from resume text.

    Args:
        text: Full resume text.
        file_path: Path to the resume file.

    Returns:
        Dict with name, skills, experience_years, education, and resume_path.
    """
    return {
        "name": extract_name(text),
        "skills": extract_skills(text),
        "experience_years": extract_experience_years(text),
        "education": extract_education(text),
        "resume_path": file_path,
    }


class ResumeRAG:
    """
    Main class that ties together the full RAG pipeline:
    loading, chunking, embedding, metadata extraction, and vector storage.
    """

    def __init__(self, db_path="./chroma_db", model_name="all-MiniLM-L6-v2"):
        """
        Initialize the RAG system.

        Args:
            db_path: Directory path for ChromaDB persistent storage.
            model_name: Name of the sentence-transformers model to use.
        """
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)

        print(f"Initializing ChromaDB at: {db_path}")
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_or_create_collection(
            name="resumes",
            metadata={"hnsw:space": "cosine"},
        )
        self.metadata_store = {}

    def process_single_resume(self, file_path):
        """
        Process one resume file: load, chunk, extract metadata, embed, and store.

        Args:
            file_path: Path to the PDF resume.

        Returns:
            Dict with processing results (name, chunk count, metadata).
        """
        # Load PDF text
        text = load_pdf(file_path)
        if not text.strip():
            print(f"  Warning: No text extracted from {file_path}")
            return None

        # Extract metadata
        metadata = extract_metadata(text, file_path)

        # Chunk the resume by sections
        chunks = chunk_resume(text, file_path)

        # Generate embeddings for each chunk
        chunk_texts = [c["text"] for c in chunks]
        embeddings = self.model.encode(chunk_texts).tolist()

        # Prepare data for ChromaDB
        ids = []
        documents = []
        metadatas = []
        embedding_list = []

        base_name = os.path.basename(file_path).replace(".pdf", "")

        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            chunk_id = f"{base_name}_chunk_{i}"
            ids.append(chunk_id)
            documents.append(chunk["text"])
            embedding_list.append(embedding)
            metadatas.append({
                "candidate_name": metadata["name"],
                "section": chunk["section"],
                "resume_path": file_path,
                "experience_years": metadata["experience_years"],
                "skills": ", ".join(metadata["skills"]),
                "chunk_index": i,
            })

        # Store in ChromaDB
        self.collection.add(
            ids=ids,
            documents=documents,
            embeddings=embedding_list,
            metadatas=metadatas,
        )

        # Keep metadata in memory for quick lookups
        self.metadata_store[metadata["name"]] = metadata

        return {
            "name": metadata["name"],
            "chunks": len(chunks),
            "skills_found": len(metadata["skills"]),
            "experience_years": metadata["experience_years"],
            "education": metadata["education"],
        }

    def process_resumes(self, resume_dir):
        """
        Process all PDF resumes in a directory.

        Args:
            resume_dir: Path to directory containing PDF files.

        Returns:
            List of processing results for each resume.
        """
        pdf_files = sorted([
            os.path.join(resume_dir, f)
            for f in os.listdir(resume_dir)
            if f.lower().endswith(".pdf")
        ])

        if not pdf_files:
            print(f"No PDF files found in {resume_dir}")
            return []

        print(f"Found {len(pdf_files)} resumes to process.\n")
        results = []
        start_time = time.time()

        for i, file_path in enumerate(pdf_files, 1):
            print(f"[{i}/{len(pdf_files)}] Processing: {os.path.basename(file_path)}")
            result = self.process_single_resume(file_path)
            if result:
                results.append(result)
                print(f"  -> {result['name']} | {result['chunks']} chunks | "
                      f"{result['skills_found']} skills | "
                      f"{result['experience_years']} yrs exp")

        elapsed = time.time() - start_time
        total_chunks = self.collection.count()

        print(f"\nProcessing complete.")
        print(f"  Resumes processed: {len(results)}")
        print(f"  Total chunks stored: {total_chunks}")
        print(f"  Time taken: {elapsed:.2f} seconds")

        return results

    def get_collection_stats(self):
        """
        Return basic statistics about the vector database.

        Returns:
            Dict with total documents, unique candidates, and sample data.
        """
        count = self.collection.count()
        sample = self.collection.peek(limit=5)

        unique_names = set()
        if sample and sample.get("metadatas"):
            for meta in sample["metadatas"]:
                unique_names.add(meta.get("candidate_name", "Unknown"))

        return {
            "total_chunks": count,
            "sample_candidates": list(unique_names),
            "candidates_in_memory": len(self.metadata_store),
        }

    def query(self, query_text, n_results=10, where_filter=None):
        """
        Query the vector database with a text string.

        Args:
            query_text: The search query (e.g., a job description).
            n_results: Number of results to return.
            where_filter: Optional ChromaDB metadata filter dict.

        Returns:
            ChromaDB query results with documents, distances, and metadata.
        """
        query_embedding = self.model.encode([query_text]).tolist()

        query_params = {
            "query_embeddings": query_embedding,
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where_filter:
            query_params["where"] = where_filter

        return self.collection.query(**query_params)


if __name__ == "__main__":
    # Run the full pipeline
    rag = ResumeRAG()
    results = rag.process_resumes("resumes/")

    # Show stats
    print("\n--- Database Stats ---")
    stats = rag.get_collection_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")

    # Quick test query
    print("\n--- Test Query: 'machine learning engineer with Python experience' ---")
    test_results = rag.query("machine learning engineer with Python experience", n_results=5)

    for i, (doc, meta, dist) in enumerate(zip(
        test_results["documents"][0],
        test_results["metadatas"][0],
        test_results["distances"][0],
    )):
        print(f"\n  Result {i+1}:")
        print(f"    Candidate: {meta['candidate_name']}")
        print(f"    Section: {meta['section']}")
        print(f"    Similarity: {1 - dist:.4f}")
        print(f"    Preview: {doc[:120]}...")
