import chromadb
from chromadb.utils import embedding_functions
import json
import re
import numpy as np
from typing import List, Dict, Any, Optional

# Initialize ChromaDB client
client = chromadb.Client()


def load_food_data(file_path: str) -> List[Dict]:
    """Load food data from a JSON file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            food_data = json.load(file)

        for i, item in enumerate(food_data):
            # ChromaDB expects string IDs
            if 'food_id' not in item:
                item['food_id'] = str(i + 1)
            else:
                item['food_id'] = str(item['food_id'])

            # Supply defaults for missing fields
            if 'food_ingredients' not in item:
                item['food_ingredients'] = []
            if 'food_description' not in item:
                item['food_description'] = ''
            if 'cuisine_type' not in item:
                item['cuisine_type'] = 'Unknown'
            if 'food_calories_per_serving' not in item:
                item['food_calories_per_serving'] = 0

            # Combine nested food features into searchable text
            if 'food_features' in item and isinstance(item['food_features'], dict):
                taste_features = []
                for key, value in item['food_features'].items():
                    if value:
                        taste_features.append(str(value))
                item['taste_profile'] = ', '.join(taste_features)
            else:
                item['taste_profile'] = ''

        print(f"Successfully loaded {len(food_data)} food items from {file_path}")
        return food_data

    except Exception as e:
        print(f"Error loading food data: {e}")
        return []


def create_similarity_search_collection(
    collection_name: str,
    collection_metadata: dict = None
):
    """Create a ChromaDB collection with sentence transformer embeddings."""
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    sentence_transformer_ef = (
        embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    )

    return client.create_collection(
        name=collection_name,
        metadata=collection_metadata,
        configuration={
            "hnsw": {"space": "cosine"},
            "embedding_function": sentence_transformer_ef
        }
    )

def populate_similarity_collection(collection, food_items: List[Dict]):
    """Populate the collection with food data and generate embeddings."""
    documents = []
    metadatas = []
    ids = []
    used_ids = set()

    for i, food in enumerate(food_items):
        # Build the text that the embedding model will read
        text = f"Name: {food['food_name']}. "
        text += f"Description: {food.get('food_description', '')}. "
        text += f"Ingredients: {', '.join(food.get('food_ingredients', []))}. "
        text += f"Cuisine: {food.get('cuisine_type', 'Unknown')}. "
        text += f"Cooking method: {food.get('cooking_method', '')}. "

        taste_profile = food.get('taste_profile', '')
        if taste_profile:
            text += f"Taste and features: {taste_profile}. "

        health_benefits = food.get('food_health_benefits', '')
        if health_benefits:
            text += f"Health benefits: {health_benefits}. "

        nutrition = food.get('food_nutritional_factors')
        if isinstance(nutrition, dict):
            nutrition_text = ', '.join(
                f"{key}: {value}" for key, value in nutrition.items()
            )
            text += f"Nutrition: {nutrition_text}."

        # Give duplicate IDs a unique suffix
        base_id = str(food.get('food_id', i))
        unique_id = base_id
        counter = 1

        while unique_id in used_ids:
            unique_id = f"{base_id}_{counter}"
            counter += 1

        used_ids.add(unique_id)

        documents.append(text)
        ids.append(unique_id)
        metadatas.append({
            "name": food["food_name"],
            "cuisine_type": food.get("cuisine_type", "Unknown"),
            "ingredients": ", ".join(food.get("food_ingredients", [])),
            "calories": food.get("food_calories_per_serving", 0),
            "description": food.get("food_description", ""),
            "cooking_method": food.get("cooking_method", ""),
            "health_benefits": food.get("food_health_benefits", ""),
            "taste_profile": food.get("taste_profile", "")
        })

    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )

    print(f"Added {len(food_items)} food items to collection")


def perform_similarity_search(
    collection,
    query: str,
    n_results: int = 5
) -> List[Dict]:
    """Perform similarity search and return formatted results."""
    try:
        results = collection.query(
            query_texts=[query],
            n_results=n_results
        )

        if not results or not results['ids'] or not results['ids'][0]:
            return []

        formatted_results = []

        for i, food_id in enumerate(results['ids'][0]):
            metadata = results['metadatas'][0][i]
            distance = results['distances'][0][i]

            formatted_results.append({
                'food_id': food_id,
                'food_name': metadata['name'],
                'food_description': metadata['description'],
                'cuisine_type': metadata['cuisine_type'],
                'food_calories_per_serving': metadata['calories'],
                'similarity_score': 1 - distance,
                'distance': distance,
                'food_ingredients': metadata.get('ingredients', ''),
                'food_health_benefits': metadata.get('health_benefits', ''),
                'cooking_method': metadata.get('cooking_method', ''),
                'taste_profile': metadata.get('taste_profile', '')
            })

        return formatted_results

    except Exception as e:
        print(f"Error in similarity search: {e}")
        return []


def perform_filtered_similarity_search(
    collection,
    query: str,
    cuisine_filter: Optional[str] = None,
    max_calories: Optional[int] = None,
    n_results: int = 5
) -> List[Dict]:
    """Perform similarity search with metadata filters."""
    filters = []

    if cuisine_filter:
        filters.append({"cuisine_type": cuisine_filter})

    if max_calories is not None:
        filters.append({"calories": {"$lte": max_calories}})

    where_clause = None

    if len(filters) == 1:
        where_clause = filters[0]
    elif len(filters) > 1:
        where_clause = {"$and": filters}

    try:
        results = collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where_clause
        )

        if not results or not results['ids'] or not results['ids'][0]:
            return []

        formatted_results = []

        for i, food_id in enumerate(results['ids'][0]):
            metadata = results['metadatas'][0][i]
            distance = results['distances'][0][i]

            formatted_results.append({
                'food_id': food_id,
                'food_name': metadata['name'],
                'food_description': metadata['description'],
                'cuisine_type': metadata['cuisine_type'],
                'food_calories_per_serving': metadata['calories'],
                'similarity_score': 1 - distance,
                'distance': distance,
                'food_ingredients': metadata.get('ingredients', ''),
                'food_health_benefits': metadata.get('health_benefits', ''),
                'cooking_method': metadata.get('cooking_method', ''),
                'taste_profile': metadata.get('taste_profile', '')
            })

        return formatted_results

    except Exception as e:
        print(f"Error in filtered search: {e}")
        return []