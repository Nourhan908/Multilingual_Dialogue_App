
from rag.chatbot import DocumentationChatbot

bot = DocumentationChatbot()

questions = [
    "What is the GRU model?",
    "How do I generate a Spanish response?",
    "What does BLEU measure?",
    "Can this application diagnose medical diseases?"
]

for question in questions:

    result = bot.ask(question)

    print("\n" + "=" * 60)
    print("QUESTION:", question)
    print("\nANSWER:")
    print(result["answer"])

    print("\nSOURCES:")
    for source in result["sources"]:
        print(
            source["source"],
            "Similarity:",
            round(source["score"], 4)
        )
