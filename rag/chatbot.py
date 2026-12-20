
from rag.retriever import build_index, retrieve


class DocumentationChatbot:

    def __init__(self):
        self.documents, self.vectorizer, self.matrix = build_index()

    def ask(self, question):

        results = retrieve(
            question,
            self.documents,
            self.vectorizer,
            self.matrix,
            top_k=3,
            min_score=0.05
        )

        # Reject questions with no sufficiently relevant passage.
        if not results:
            return {
                "answer": (
                    "I couldn't find relevant information "
                    "in the application documentation. "
                    "Please ask a question about the application."
                ),
                "sources": []
            }

        answer = (
            "According to the application documentation:\n\n"
        )

        for result in results[:2]:
            answer += result["text"] + "\n\n"

        return {
            "answer": answer.strip(),
            "sources": results[:2]
        }
