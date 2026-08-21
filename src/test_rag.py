from rag_module import RAGHelper

def main():
    rag = RAGHelper(docs_path="data/clinical_notes/")
    rag.build_index()
    print("Index built successfully!")

    question = "What are the symptoms of Wilson's disease?"
    results = rag.query(question)

    print("Top relevant documents:")
    for i, doc in enumerate(results, 1):
        print(f"\n--- Document {i} ---")
        print(doc[:500], "...")

    answer = rag.generate_answer(question)
    print("\nGenerated answer:")
    print(answer)

if __name__ == "__main__":
    main()
