from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
import hashlib
import logging
import os

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Конфигурация
MODEL_NAME = "ai-forever/sbert_large_nlu_ru"
QDRANT_HOST = os.getenv('QDRANT_HOST', 'localhost')
QDRANT_PORT = os.getenv('QDRANT_PORT', '6333')
COLLECTION_NAME = "holocron_rag"
BATCH_SIZE = 100

def initializate_model():
    model = SentenceTransformer(MODEL_NAME)
    return model


def initializate_qdrant_client():
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

    try:
        collections = client.get_collections()
        logger.info(f"Подключение к Qdrant установлено. Доступно коллекций: {len(collections.collections)}")
    except Exception as e:
        logger.error(f"Ошибка подключения к Qdrant: {e}")
        raise

    return client

# создаем коллекцию в qdrant
def recreate_collection(client, model, collection_name):
    try:
        client.recreate_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=model.get_sentence_embedding_dimension(),
                distance=Distance.COSINE
            )
        )
        logger.info(f"Коллекция '{COLLECTION_NAME}' создана")
    except Exception as e:
        logger.error(f"Ошибка создания коллекции: {e}")
        raise

# генерируем уникальный ID для чанка на основе метаданных
def generate_chunk_id(chunk_metadata):
    # Используем source_file и chunk_index для уникальности
    id_string = f"{chunk_metadata['source_file']}_{chunk_metadata['chunk_index']}"
    return hashlib.md5(id_string.encode()).hexdigest()

# создает эмбеддинги для всех чанков
def create_embeddings(model, chunks):
    if not chunks:
        logger.warning("Нет чанков для создания эмбеддингов")
        return []
    
    texts = [chunk["text"] for chunk in chunks]

    logger.info(f"Создание эмбеддингов для {len(texts)} чанков...")

    vectors = model.encode(
        texts,
        show_progress_bar =True,
        batch_size=32,
        convert_to_numpy=True
    )

    logger.info("Эмбеддинги созданы")
    return vectors

# подготавливаем точки для закрзуки в qdrant
def prepare_points(chunks, vectors):
    points = []

    for idx, (chunk, vector) in enumerate(zip(chunks, vectors)):
        chunk_id = generate_chunk_id(chunk["metadata"])

        # Be resilient: some metadata entries may use 'source_file' instead of 'filename'
        filename = chunk["metadata"].get("filename") or chunk["metadata"].get("source_file") or ""

        payload = {
            "text": chunk["text"],
            "company": chunk["metadata"].get("company"),
            "departments": chunk["metadata"].get("departments"),
            "filename": filename,
            "chunk_index": chunk["metadata"].get("chunk_index"),
            "total_chunks": chunk["metadata"].get("total_chunks")
        }

        point = PointStruct(
            id=chunk_id,
            vector=vector.tolist(),
            payload=payload
        )

        logger.info("====================")
        logger.info(f"filename = {filename}")
        logger.info(f"chunk_index = {payload['chunk_index']}")
        logger.info(f"total_chunks = {payload['total_chunks']}")
        logger.info("====================")

        points.append(point)
    
    return points

# загружаем точки в qdrant
def upload_to_qdrant(client, points):
    if not points:
        logger.warning("Нет точек для загрузки")
        return
    
    total_points = len(points)
    logger.info(f"Начинаю загрузку {total_points} точек в Qdrant...")

# Загружаем батчами для эффективности
    for i in range(0, total_points, BATCH_SIZE):
        batch = points[i:i + BATCH_SIZE]
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=batch
        )
        logger.info(f"Загружено {min(i + BATCH_SIZE, total_points)}/{total_points}")
    
    logger.info(f"Загрузка завершена! Всего загружено {total_points} чанков")


# главная функция файла. Создает эмбеддинги и загружает их в Qdrant
def vectorize_and_upload(chunks):
    # 1. Иницилизация
    model = initializate_model()
    client = initializate_qdrant_client()

    # 2. Подготовка коллекции
    recreate_collection(client, model, COLLECTION_NAME)

    # 3. Создание эмбеддингов
    vectors = create_embeddings(model, chunks)

    if len(vectors) != len(chunks):
        logger.error(f"Количесво векторов ({len(vectors)}) не совпадает с количеством чанков ({len(chunks)})")
        return
    
    # 4. Подготовка точек
    points = prepare_points(chunks, vectors)

    # 5. Загрузка в Qdrant
    upload_to_qdrant(client, points)

    logger.info("Процесс завершен успешно!")