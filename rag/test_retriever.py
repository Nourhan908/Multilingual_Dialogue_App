
from retriever import build_index, retrieve


documents, vectorizer, matrix = build_index()

questions = [
    "How can I generate a Spanish response?",
    "What is the difference between GRU and Transformer?",
    "What does BLEU measure?",
    "How can I compare all three models?",
    "What is the purpose of the help chatbot?"
]

for question in questions:

    print("\n" + "=" * 65)
    print("QUESTION:", question)

    results = retrieve(
        question,
        documents,
        vectorizer,
        matrix,
        top_k=3
    )

    if not results:
        print("No relevant documentation found.")
        continue

    for i, result in enumerate(results, 1):
        print(f"\nRetrieved passage {i}")
        print("Source:", result["source"])
        print("Similarity:", round(result["score"], 4))
        print("Content:", result["text"][:500])
