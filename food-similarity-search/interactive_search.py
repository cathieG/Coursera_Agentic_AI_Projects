from shared_functions import (
    load_food_data,
    create_similarity_search_collection,
    populate_similarity_collection,
    perform_similarity_search,
)

# Store the food data after loading
food_items = []


def interactive_food_chatbot(collection):
    """Accept food searches and commands from the terminal."""
    print("\n" + "=" * 50)
    print("INTERACTIVE FOOD SEARCH")
    print("=" * 50)
    print("Commands:")
    print("  Type a food name or description to search")
    print("  'help' or 'h' - Show help")
    print("  'quit', 'exit', or 'q' - Exit")
    print("  Ctrl+C - Interrupt and exit")
    print("-" * 50)

    while True:
        try:
            user_input = input("\nSearch for food: ").strip()

            if not user_input:
                print("Please enter a search term or 'help'.")
                continue

            command = user_input.lower()

            if command in ["quit", "exit", "q"]:
                print("\nThank you for using the system. Goodbye!")
                break

            elif command in ["help", "h"]:
                show_help_menu()

            else:
                handle_food_search(collection, user_input)

        except KeyboardInterrupt:
            print("\nSystem interrupted. Goodbye!")
            break

        except Exception as error:
            print(f"Error processing request: {error}")


def show_help_menu():
    """Display search examples and available commands."""
    print("\nHELP MENU")
    print("-" * 30)

    print("Search examples:")
    print("  chocolate dessert")
    print("  Italian food")
    print("  sweet treats")
    print("  baked goods")
    print("  low calorie")

    print("\nCommands:")
    print("  help or h          - Show this menu")
    print("  quit, exit, or q   - Exit the system")
    print("  Ctrl+C             - Interrupt and exit")


def handle_food_search(collection, query):
    """Search for foods and display the recommendations."""
    print(f"\nSearching for '{query}'...")
    print("Please wait...")

    results = perform_similarity_search(
        collection,
        query,
        n_results=5
    )

    if not results:
        print("No search results returned.")
        print("Try keywords such as:")
        print("  Cuisines: Italian, American")
        print("  Ingredients: chocolate, flour, cheese")
        print("  Descriptions: sweet, baked, dessert")
        return

    print(f"\nFound {len(results)} recommendations:")
    print("=" * 60)

    for i, result in enumerate(results, start=1):
        print(f"\n{i}. {result['food_name']}")
        print(
            f"   Cosine similarity: "
            f"{result['similarity_score']:.3f}"
        )
        print(f"   Cuisine: {result['cuisine_type']}")
        print(
            f"   Calories: "
            f"{result['food_calories_per_serving']} per serving"
        )
        print(f"   Description: {result['food_description']}")

        if i < len(results):
            print("   " + "-" * 50)

    print("=" * 60)

    suggest_related_searches(results)


def suggest_related_searches(results):
    """Suggest further searches using the current results."""
    if not results:
        return

    cuisines = list(dict.fromkeys(
        result['cuisine_type'] for result in results
    ))

    print("\nRelated searches you might like:")

    for cuisine in cuisines[:3]:
        print(f"  Try '{cuisine} dishes' for more {cuisine} options")

    avg_calories = sum(
        result['food_calories_per_serving'] for result in results
    ) / len(results)

    if avg_calories > 350:
        print("  Try 'low calorie' to explore lighter options")
    else:
        print("  Try 'hearty meal' for more substantial dishes")



def main():
    """Initialize the interactive food search system."""
    global food_items

    try:
        print("Interactive Food Recommendation System")
        print("=" * 50)
        print("Loading food database...")

        food_items = load_food_data("./FoodDataSet.json")

        if not food_items:
            print("No food data loaded. Check the dataset file.")
            return

        print(f"Loaded {len(food_items)} food items successfully")

        collection = create_similarity_search_collection(
            "interactive_food_search",
            {"description": "A collection for interactive food search"}
        )

        populate_similarity_collection(collection, food_items)

        interactive_food_chatbot(collection)

    except Exception as error:
        print(f"Error initializing system: {error}")


if __name__ == "__main__":
    main()