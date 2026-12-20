
from pathlib import Path
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCUMENTATION_DIR = PROJECT_ROOT / "documentation"

# Generic terms that should not count as meaningful topic matches.
GENERIC_TERMS = {
    "application", "app", "system", "project",
    "can", "could", "would", "should",
    "tell", "explain", "describe", "please",
    "what", "how", "does", "do", "is", "are",
    "the", "this", "that", "about", "me"
}


def load_documents():
    """Load Markdown files and split them into smaller sections."""

    chunks = []

    for file_path in DOCUMENTATION_DIR.glob("*.md"):
        content = file_path.read_text(encoding="utf-8")

        sections = re.split(r"(?m)^#{2,3}\s+", content)

        for section in sections:
            section = section.strip()

            if len(section) < 40:
                continue

            chunks.append({
                "text": section,
                "source": file_path.name
            })

    return chunks


def build_index():
    """Create a TF-IDF search index."""

    documents = load_documents()

    if not documents:
        raise ValueError("No documentation files were found.")

    texts = [doc["text"] for doc in documents]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        sublinear_tf=True,
        stop_words="english"
    )

    matrix = vectorizer.fit_transform(texts)

    return documents, vectorizer, matrix


def retrieve(
    query,
    documents,
    vectorizer,
    matrix,
    top_k=3,
    min_score=0.05
):
    """Retrieve relevant passages and reject unsupported topics."""

    if not query or not query.strip():
        return []

    analyzer = vectorizer.build_analyzer()

    query_terms = set(analyzer(query))

    meaningful_terms = {
        term for term in query_terms
        if term not in GENERIC_TERMS
    }

    # Reject questions with no meaningful searchable topic.
    if not meaningful_terms:
        return []

    # Check whether the question contains a topic covered by the docs.
    vocabulary = set(vectorizer.vocabulary_.keys())

    if not meaningful_terms.intersection(vocabulary):
        return []

    query_vector = vectorizer.transform([query])

    scores = cosine_similarity(
        query_vector,
        matrix
    ).flatten()

    ranked_indices = scores.argsort()[::-1]

    results = []

    for index in ranked_indices:
        score = float(scores[index])

        if score < min_score:
            break

        document_terms = set(analyzer(documents[index]["text"]))

        # Require a meaningful term overlap with the passage.
        if not meaningful_terms.intersection(document_terms):
            continue

        results.append({
            "text": documents[index]["text"],
            "source": documents[index]["source"],
            "score": score
        })

        if len(results) >= top_k:
            break

    return results
