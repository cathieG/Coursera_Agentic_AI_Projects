from pathlib import Path
from time import perf_counter

from shared_functions import (
    load_food_data,
    create_similarity_search_collection,
    populate_similarity_collection,
    perform_similarity_search,
    perform_filtered_similarity_search,
)
from enhanced_rag_chatbot import (
    generate_llm_rag_response,
    generate_fallback_response,
)

def setup_comparison_collection():
    """Load the dataset once for all comparison approaches."""
    dataset_path = Path(__file__).resolve().with_name(
        "FoodDataSet.json"
    )
    food_items = load_food_data(str(dataset_path))

    if not food_items:
        raise RuntimeError("No food data loaded.")

    collection = create_similarity_search_collection(
        "system_comparison"
    )
    populate_similarity_collection(collection, food_items)

    return collection


def compare_interactive_search(collection, query):
    """Measure basic retrieval and display its results."""
    print("\n1. INTERACTIVE SEARCH APPROACH")
    print("-" * 40)

    start_time = perf_counter()
    results = perform_similarity_search(
        collection, query, n_results=3
    )
    elapsed = perf_counter() - start_time

    for i, result in enumerate(results, start=1):
        print(f"\n{i}. {result['food_name']}")
        print(
            f"   Cosine similarity: "
            f"{result['similarity_score']:.3f}"
        )
        print(f"   {result['food_description']}")

    print(f"\nReturned foods: {len(results)}")
    print(f"Retrieval time: {elapsed:.3f} seconds")

    return elapsed


def compare_advanced_search(collection, query, cuisine_filter="Indian"):
    """Measure retrieval restricted to a particular cuisine."""
    print("\n2. ADVANCED SEARCH APPROACH")
    print("-" * 40)
    print(f"Cuisine filter: {cuisine_filter}")

    start_time = perf_counter()
    results = perform_filtered_similarity_search(
        collection,
        query,
        cuisine_filter=cuisine_filter,
        n_results=3
    )
    elapsed = perf_counter() - start_time

    if not results:
        print("No foods matched the query and cuisine restriction.")

    for i, result in enumerate(results, start=1):
        print(f"\n{i}. {result['food_name']}")
        print(f"   Cuisine: {result['cuisine_type']}")
        print(
            f"   Calories: "
            f"{result['food_calories_per_serving']} per serving"
        )
        print(
            f"   Cosine similarity: "
            f"{result['similarity_score']:.3f}"
        )

    print(f"\nReturned foods: {len(results)}")
    print(f"Filtered retrieval time: {elapsed:.3f} seconds")

    return elapsed


def compare_rag_search(collection, query):
    """Measure retrieval plus generation, identifying fallback runs."""
    print("\n3. RAG CHATBOT APPROACH")
    print("-" * 40)

    start_time = perf_counter()

    results = perform_similarity_search(
        collection, query, n_results=3
    )

    if not results:
        print("No foods retrieved. Generation was skipped.")
        return None

    response = generate_llm_rag_response(query, results)
    elapsed = perf_counter() - start_time

    print(f"\nRetrieved foods: {len(results)}")
    print(f"Bot: {response}")

    fallback_response = generate_fallback_response(query, results)

    if response == fallback_response:
        print("\nThis run used the database-only fallback.")
        print(f"Retrieval and fallback time: {elapsed:.3f} seconds")
        return None

    print(
        f"\nRetrieval plus OpenAI generation time: "
        f"{elapsed:.3f} seconds"
    )

    return elapsed


def main():
    """Compare retrieval, filtered retrieval, and real RAG."""
    print("FOOD SEARCH SYSTEMS COMPARISON")
    print("=" * 60)

    collection = setup_comparison_collection()
    test_query = "chocolate dessert"

    print(f"\nShared query: {test_query}")

    basic_time = compare_interactive_search(
        collection, test_query
    )

    filtered_time = compare_advanced_search(
        collection,
        test_query,
        cuisine_filter="Indian"
    )

    rag_time = compare_rag_search(
        collection, test_query
    )

    print("\nSYSTEM COMPARISON SUMMARY")
    print("=" * 60)
    print("Basic: semantic ranking across the dataset.")
    print("Advanced: semantic ranking with a cuisine restriction.")
    print("RAG: retrieved records plus generated explanations.")

    print("\nIllustrative timings — database setup excluded:")
    print(f"  Basic retrieval: {basic_time:.3f} seconds")
    print(f"  Filtered retrieval: {filtered_time:.3f} seconds")

    if rag_time is not None:
        print(
            f"  Retrieval plus OpenAI generation: "
            f"{rag_time:.3f} seconds"
        )
    else:
        print("  OpenAI RAG timing unavailable: fallback or skipped generation.")

    print("\nThese are single-run measurements of different workloads.")
    print("RAG includes an external API request and text generation.")


if __name__ == "__main__":
    main()