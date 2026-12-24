from shared_functions import (
    load_food_data,
    create_similarity_search_collection,
    populate_similarity_collection,
    perform_similarity_search,
    perform_filtered_similarity_search,
)


def main():
    """Initialize the advanced food search system."""
    try:
        print("Advanced Food Search System")
        print("=" * 50)
        print("Loading food database...")

        food_items = load_food_data("./FoodDataSet.json")

        if not food_items:
            print("No food data loaded. Check the dataset file.")
            return

        print(f"Loaded {len(food_items)} food items successfully")

        collection = create_similarity_search_collection(
            "advanced_food_search",
            {"description": "A collection for advanced search demos"}
        )

        populate_similarity_collection(collection, food_items)

        interactive_advanced_search(collection)

    except Exception as error:
        print(f"Error initializing advanced search system: {error}")


def interactive_advanced_search(collection):
    """Display search options and handle menu selections."""
    print("\n" + "=" * 50)
    print("ADVANCED SEARCH WITH FILTERS")
    print("=" * 50)
    print("Search options:")
    print("  1. Basic similarity search")
    print("  2. Cuisine-filtered search")
    print("  3. Calorie-filtered search")
    print("  4. Combined filters search")
    print("  5. Demonstration mode")
    print("  6. Help")
    print("  7. Exit")
    print("-" * 50)

    while True:
        try:
            choice = input("\nSelect option (1-7): ").strip()

            if choice == "1":
                perform_basic_search(collection)
            elif choice == "2":
                perform_cuisine_filtered_search(collection)
            elif choice == "3":
                perform_calorie_filtered_search(collection)
            elif choice == "4":
                perform_combined_filtered_search(collection)
            elif choice == "5":
                run_search_demonstrations(collection)
            elif choice == "6":
                show_advanced_help()
            elif choice == "7":
                print("Exiting Advanced Search System. Goodbye!")
                break
            else:
                print("Invalid option. Please select 1-7.")

        except KeyboardInterrupt:
            print("\nSystem interrupted. Goodbye!")
            break

        except Exception as error:
            print(f"Error: {error}")


def perform_basic_search(collection):
    """Perform similarity search without metadata filters."""
    print("\nBASIC SIMILARITY SEARCH")
    print("-" * 30)

    query = input("Enter search query: ").strip()

    if not query:
        print("Please enter a search term.")
        return

    print(f"\nSearching for '{query}'...")

    results = perform_similarity_search(
        collection,
        query,
        n_results=5
    )

    display_search_results(results, "Basic Search Results")


def perform_cuisine_filtered_search(collection):
    """Search for similar foods within a selected cuisine."""
    print("\nCUISINE-FILTERED SEARCH")
    print("-" * 30)

    stored_foods = collection.get(include=["metadatas"])
    cuisines = sorted({
        metadata["cuisine_type"]
        for metadata in (stored_foods["metadatas"] or [])
    })

    if not cuisines:
        print("No cuisines are available.")
        return

    print("Available cuisines:")
    for i, cuisine in enumerate(cuisines, start=1):
        print(f"  {i}. {cuisine}")

    query = input("\nEnter search query: ").strip()

    if not query:
        print("Please enter a search term.")
        return

    cuisine_choice = input(
        "Enter cuisine number or cuisine name: "
    ).strip()

    cuisine_filter = None

    if cuisine_choice.isdecimal():
        index = int(cuisine_choice) - 1
        if 0 <= index < len(cuisines):
            cuisine_filter = cuisines[index]
    else:
        for cuisine in cuisines:
            if cuisine.casefold() == cuisine_choice.casefold():
                cuisine_filter = cuisine
                break

    if cuisine_filter is None:
        print("Invalid cuisine selection.")
        return

    print(f"\nSearching for '{query}' in {cuisine_filter} cuisine...")

    results = perform_filtered_similarity_search(
        collection,
        query,
        cuisine_filter=cuisine_filter,
        n_results=5
    )

    display_search_results(
        results,
        f"Cuisine-Filtered Results ({cuisine_filter})"
    )


def perform_calorie_filtered_search(collection):
    """Search for similar foods with an optional calorie limit."""
    print("\nCALORIE-FILTERED SEARCH")
    print("-" * 30)

    query = input("Enter search query: ").strip()

    if not query:
        print("Please enter a search term.")
        return

    max_calories_input = input(
        "Enter maximum calories (Enter for no limit): "
    ).strip()

    max_calories = None

    if max_calories_input:
        try:
            max_calories = int(max_calories_input)
        except ValueError:
            print("Please enter a whole number, or leave the limit blank.")
            return

        if max_calories < 0:
            print("The calorie limit must be zero or greater.")
            return

    calorie_text = (
        f"at most {max_calories} calories"
        if max_calories is not None
        else "no calorie limit"
    )

    print(f"\nSearching for '{query}' with {calorie_text}...")

    results = perform_filtered_similarity_search(
        collection,
        query,
        max_calories=max_calories,
        n_results=5
    )

    display_search_results(
        results,
        f"Calorie-Filtered Results ({calorie_text})"
    )


def perform_combined_filtered_search(collection):
    """Search using optional cuisine and calorie restrictions."""
    print("\nCOMBINED FILTERS SEARCH")
    print("-" * 30)

    query = input("Enter search query: ").strip()

    if not query:
        print("Please enter a search term.")
        return

    cuisine = input("Enter cuisine type (Enter for any): ").strip()
    cuisine_filter = None

    if cuisine:
        stored_foods = collection.get(include=["metadatas"])
        cuisine_lookup = {
            metadata["cuisine_type"].casefold(): metadata["cuisine_type"]
            for metadata in (stored_foods["metadatas"] or [])
        }

        cuisine_filter = cuisine_lookup.get(cuisine.casefold())

        if cuisine_filter is None:
            print("Unknown cuisine. Use option 2 to see available cuisines.")
            return

    max_calories_input = input(
        "Enter maximum calories (Enter for no limit): "
    ).strip()

    max_calories = None

    if max_calories_input:
        try:
            max_calories = int(max_calories_input)
        except ValueError:
            print("Please enter a whole number, or leave the limit blank.")
            return

        if max_calories < 0:
            print("The calorie limit must be zero or greater.")
            return

    filter_description = []

    if cuisine_filter:
        filter_description.append(f"cuisine: {cuisine_filter}")

    if max_calories is not None:
        filter_description.append(f"at most {max_calories} calories")

    filter_text = (
        ", ".join(filter_description)
        if filter_description
        else "no filters"
    )

    print(f"\nSearching for '{query}' with {filter_text}...")

    results = perform_filtered_similarity_search(
        collection,
        query,
        cuisine_filter=cuisine_filter,
        max_calories=max_calories,
        n_results=5
    )

    display_search_results(
        results,
        f"Combined Filtered Results ({filter_text})"
    )


def run_search_demonstrations(collection):
    """Run predefined examples of different filtering options."""
    print("\nSEARCH DEMONSTRATIONS")
    print("=" * 40)

    demonstrations = [
        {
            "title": "Italian Cuisine Search",
            "query": "creamy pasta",
            "cuisine_filter": "Italian",
            "max_calories": None
        },
        {
            "title": "Meals With At Most 300 Calories",
            "query": "healthy meal",
            "cuisine_filter": None,
            "max_calories": 300
        },
        {
            "title": "Japanese Dishes With At Most 250 Calories",
            "query": "light fresh meal",
            "cuisine_filter": "Japanese",
            "max_calories": 250
        }
    ]

    for i, demo in enumerate(demonstrations, start=1):
        print(f"\n{i}. {demo['title']}")
        print(f"   Query: {demo['query']}")

        filters = []

        if demo["cuisine_filter"]:
            filters.append(f"Cuisine: {demo['cuisine_filter']}")

        if demo["max_calories"] is not None:
            filters.append(
                f"Maximum calories: {demo['max_calories']}"
            )

        if filters:
            print(f"   Filters: {', '.join(filters)}")

        results = perform_filtered_similarity_search(
            collection,
            demo["query"],
            cuisine_filter=demo["cuisine_filter"],
            max_calories=demo["max_calories"],
            n_results=3
        )

        display_search_results(
            results,
            demo["title"],
            show_details=False
        )

        input("\nPress Enter to continue...")


def display_search_results(results, title, show_details=True):
    """Display search results in detailed or compact form."""
    print(f"\n{title}")
    print("=" * 50)

    if not results:
        print("No matching results returned.")
        print("Try adjusting your search terms or filters.")
        return

    for i, result in enumerate(results, start=1):
        score = result["similarity_score"]

        if show_details:
            print(f"\n{i}. {result['food_name']}")
            print(f"   Cosine similarity: {score:.3f}")
            print(f"   Cuisine: {result['cuisine_type']}")
            print(
                f"   Calories: "
                f"{result['food_calories_per_serving']} per serving"
            )
            print(f"   Description: {result['food_description']}")
        else:
            print(
                f"  {i}. {result['food_name']} "
                f"(cosine similarity: {score:.3f})"
            )

    print("=" * 50)


def show_advanced_help():
    """Explain the search modes and available controls."""
    print("\nADVANCED SEARCH HELP")
    print("=" * 40)

    print("Search types:")
    print("  1. Basic search - Similarity search without filters")
    print("  2. Cuisine filter - Restrict results to one cuisine")
    print("  3. Calorie filter - Apply a maximum calorie limit")
    print("  4. Combined filters - Apply cuisine and calorie limits")
    print("  5. Demonstrations - Run three predefined examples")

    print("\nTips:")
    print("  Use descriptive terms such as creamy, spicy, or light.")
    print("  Enter cuisine and calorie restrictions when prompted.")
    print("  Leave optional filters blank to skip them.")
    print("  Calorie limits must be whole numbers, zero or greater.")
    print("  A limit of 300 includes foods with exactly 300 calories.")

    print("\nControls:")
    print("  Select 6 to show this help.")
    print("  Select 7 or press Ctrl+C to exit.")

if __name__ == "__main__":
    main()