from qdrant_client import QdrantClient

client = QdrantClient(url="http://localhost:6333")
collection_name = "holocron_rag"  # имя вашей коллекции

# Проверяем, существует ли коллекция
collection_info = client.get_collection(collection_name=collection_name)
print(f"Статус коллекции: {collection_info.status}")
print(f"Количество точек (чанков) в коллекции: {collection_info.points_count}")

# Выводим несколько первых точек для проверки payload
points, _ = client.scroll(
    collection_name=collection_name,
    limit=3,  # посмотреть первые 3 чанка
    with_payload=True,
    with_vectors=False
)
print("\nПример содержимого первых 3 чанков:")
for point in points:
    print(f"ID: {point.id}")
    print(f"Payload: {point.payload}")
    print("-" * 40)