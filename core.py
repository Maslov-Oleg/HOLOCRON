from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance
from qdrant_client.models import PointStruct

from openai import OpenAI
from chonkie import SentenceChunker
import hashlib

import os
import glob
import json

from dotenv import load_dotenv, find_dotenv

from qdrant_uploader import COLLECTION_NAME



load_dotenv(find_dotenv())

DEPSEEK_API = os.getenv('DEEPSEEK_API')

model = SentenceTransformer("ai-forever/sbert_large_nlu_ru")

client = QdrantClient(host=os.getenv('QDRANT_HOST', 'localhost'), 
                      port=int(os.getenv('QDRANT_PORT', '6333')))

chunker = SentenceChunker(chunk_size=512, chunk_overlap=100, tokenizer="character")



# ----- временные глобальные переменные для тестов -----
company_name = "техностайл"
folder_path = "./documents/1221390178"
departments_dict = {
    "Администрация": ["Админ"],
    "Отдел разработки": ["Backend-разработчик", "Frontend-разработчик", "Мобильный разработчик"],
    "Отдел аналитики": ["бизнес аналитик", "аналитик аудитории и взаимодействия с ней"],
    "Отдел hr": ["hr менеджер", "коуч"]
}
employee_query = "Какой этап рекрутинга следует после «Поиска и привлечения»?"
employee_company = "техностайл"
employee_department ="Отдел hr"
employee_role = "hr менеджер"
# ----- временные глобальные переменные для тестов -----


# разбиваем документ на чанки и присваиваем метаднные
def create_documents_chunks(file_content: str, metadata: dict) -> list:
    chunks_with_metadata = []

    if not file_content.strip():
        return chunks_with_metadata
    
    chunks = chunker.chunk(file_content)

    for i, chunk_text in enumerate(chunks):
        # создаем уникальный ID для чанка
        chunk_hash = hashlib.md5(f"{metadata.get('filename', '')}_{i}".encode()).hexdigest()

        # формируем метаданные для чанка
        chunk_metadata = {
            **metadata,
            "chunk_index": i,
            "total_chunks": len(chunks)
        }

        chunks_with_metadata.append({
            "id": chunk_hash,
            "text": chunk_text,
            "metadata": chunk_metadata
        })

    return chunks_with_metadata   



# читаем и классифицируем все файлы из LLM
def read_text_for_rag(folder_path: str, company_name: str, departments_dict: dict):
    all_files_with_meta = [] 
    
    # ищем все .txt файлы во всех подпапках
    txt_files = glob.glob(os.path.join(folder_path, "**/*.txt"), recursive=True) 

    if not txt_files:
        raise FileNotFoundError(f"В папке {folder_path} не найдены txt-файлы")
    
    for file_path in txt_files:
        try:
            filename = os.path.basename(file_path)  # получем имя файла, без пути
            with open(file_path, "r", encoding="utf-8") as file:
                content = file.read() 
            
            print(f"\n\nКлассифицирую файл: {filename}")
            
            classification = classify_file_wth_llm(
                file_content=content,
                filename=filename,
                company_name=company_name,
                departments_dict=departments_dict
            )

            classification["source_file"] = filename

            print(f"  Результат: {classification['departments']}")
            print(f"  Объяснение: {classification['reasoning']}")

            document_chunks = create_documents_chunks(content, classification)

            if document_chunks:
                print(f"    Создано {len(document_chunks)} чанков")

            all_files_with_meta.extend(document_chunks)

        # при ошибке чтения файла пропускаем его
        except Exception as e: 
            print(f"Ошибка при обработке файла {file_path}: {e}")
            continue    

    if not all_files_with_meta:
        raise ValueError("Не удалось создать чанки из документов")

    return all_files_with_meta






# классифицируем файлы по отделам с LLM
def classify_file_wth_llm(file_content: str, filename: str, company_name: str, departments_dict: dict) -> dict:
    # преобразуем словрь отделов в читаемою строку для LLM
    departments_str = "\n".join([f"- {dept}: {', '.join(roles)}" for dept, roles in departments_dict.items()])

    prompt = f"""
    Ты — классификатор документов для корпоративной RAG-системы.

    ИНФОРМАЦИЯ О КОМПАНИИ:
    - Название компании: {company_name}
    - Структура отделов и ролей:
    {departments_str}

    ЗАДАЧА:
    Проанализируй содержание файла и определи:
    К каким отделам относится этот файл (может быть несколько)

    ИНСТРУКЦИИ:
    1. Анализируй только фактическое содержание файла
    2. Если информация явно относится к отделу — добавь его в список
    3. Если информации мало или она общая — не добавляй отдел
    4. Файл может относиться к 1 или к нескольким отделам.
    5. Всегда включай компанию: {company_name}
    6. Анализируй название файла, если там указано для какого отдела этот файл, то обязательно добавь этот отдел.
    7. Если по названию файла, ты не можешь определить отдел или ты не уверен, то анализируй само содержание файла.
    8. Все файлы относятся к компании, если ты не нашел конкретное упоминание отделов компании, то распределяй по смыслу содержимого
    Так например программный код явно будет относится к программистам. Бухгалтерские отчеты, таблицы к бухгалтерам или аналитикам
    9. Ты не решаешь относится или не относится ли файл к компании {company_name}

    ФАЙЛ: {filename}
    СОДЕРЖАНИЕ:
    {file_content}

    ФОРМАТ ОТВЕТА (строго JSON):
    {{
        "company": "{company_name}",
        "departments": ["Отдел1", "Отдел2", ...],
        "reasoning": "краткое объяснение выбора"
    }}

    Верни ТОЛЬКО JSON, без дополнительного текста.
    """

    try:
        llm_client = OpenAI(api_key=DEPSEEK_API, base_url="https://api.deepseek.com")

        response = llm_client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            response_format={"type": "json_object"}, # требует ответ в json
        )

        result = json.loads(response.choices[0].message.content) # берем ответ и преобразуем json в словарь

        # проверяем правильный ли ответ вернула нам LLM, нужно чтобы все поля были на месте
        if "company" not in result or "departments" not in result or len(result["departments"]) == 0 : 
            return {
                "company": company_name,
                "departments": ["Администрация"],  # если LLM не распределит документы по отделам, то видеть их будут только Админы
                "filename": filename,
                "reasoning": "Ошибка формата ответа"
            }

        result["filename"] = filename
        return result 

    except Exception as e: # ловим все ошибки (API, json и тд.)
        print(f"Ошибка при классификации файла {filename}: {e}")
        return {
            "company": company_name,
            "departments": ["Администрация"],
            "reasoning": f"Ошибка: {str(e)}"
        }
    




def initialize_rag(folder_path, company_name, departments_dict):
    from qdrant_uploader import vectorize_and_upload

    # Получаем чанки
    print("***Шаг 1. Обработка документов, получение чанков***")
    chunks = read_text_for_rag(folder_path = folder_path, company_name = company_name, departments_dict=departments_dict)
    print(f"Всего создано {len(chunks)} чанков")

    # Весторизируем и загружаем в Qdrant
    print("\n***Шаг 2. Векторизация и загрузка в Qdrant***")
    vectorize_and_upload(chunks)

    print("\n***RAG инициализирован!***")



def generate_answer_from_LLM(employee_query, employee_company, employee_department, employee_role):
    query_vector = model.encode(employee_query)
    print("Старт функции")

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector.tolist(),
        limit=20,
        with_payload=True,
        with_vectors=False
    )
    
    print(f"Найдено {len(results.points)} чанков из Qdrant")

    filtered_points = []

    for point in results.points:

        if point.payload.get("company") != employee_company:
            continue

        point_departments = point.payload.get("departments", [])
        if employee_department in point_departments:
            filtered_points.append(point)
            print(f"  Добавлен чанк: {point.payload.get('filename')} (отдел: {point_departments})")
        else:
            print(f"  Пропуск: отдел {employee_department} не в {point_departments}")
    
    print(f"Отфильтровано по доступу: {len(filtered_points)} чанков")

    if filtered_points:
        # сортируем по score, берем топ-10 релевантых чанка
        if hasattr(filtered_points[0], 'score'):
            filtered_points.sort(key=lambda x: x.score, reverse=True)
            filtered_points = filtered_points[:10]
            print(f"После сортировки по score: {len(filtered_points)} чанков")

        # Извлекаем текст, обрабатывая случаи, когда text может быть строкой или словарем
        context_parts = []
        for i, r in enumerate(filtered_points):
            text_data = r.payload.get("text")
            print(f"  Чанк {i}: тип text = {type(text_data)}")
            
            if isinstance(text_data, dict):
                actual_text = text_data.get("text", "")
                print(f"    Извлечено из словаря, длина текста: {len(actual_text)}")
            else:
                actual_text = str(text_data) if text_data else ""
                print(f"    Это строка, длина: {len(actual_text)}")
            
            context_parts.append(actual_text)
        
        context_text = "\n\n".join(context_parts)
        print('context_text', context_text)
        



    system_prompt = f"""
    Ты — корпоративный ассистент компании. Твоя задача — отвечать сотрудникам на вопросы 
    исключительно на основе предоставленного контекста из базы знаний.

    ВАЖНО: Тебе предоставлен КОНТЕКСТ, который уже прошел проверку доступа для сотрудника.
    Сотрудник {employee_role} ({employee_department}) ИМЕЕТ ПРАВО на доступ к этой информации.
    
    ТВОИ ИНСТРУКЦИИ:
    1. Найди ответ на вопрос в предоставленном контексте
    2. Если нашёл ответ — дай его развернуто, но по контексту. 
    Не нужно упоминать словосочетания по типу: "согласно контексту" или "исходя из предоствленной информации"
    3. Если не нашёл — скажи: "В предоставленной информации нет ответа на этот вопрос"
    4. НЕ ПРИДУМЫВАЙ информацию, используй только контекст
    5. НЕ ОЦЕНИВАЙ права доступа — система уже это сделала

    
    ДАННЫЕ СОТРУДНИКА:
    - Роль: {employee_role}
    - Отдел: {employee_department}
    - Все документы ниже уже прошли проверку доступа
    
    КОНТЕКСТ (документы, к которым сотрудник имеет доступ):
    {context_text}
    """

    user_message = f"Вопрос сотрудника: {employee_query}"

    if not context_text or context_text.strip() == "":
        return "Извините у вас нет доступа к этой информации"

    try:
        llm_client = OpenAI(api_key=DEPSEEK_API, base_url="https://api.deepseek.com")
        
        response = llm_client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0.1,
            stream=False
        )

        LLM_answer = response.choices[0].message.content.strip()
    except Exception as e:
        LLM_answer = f"Ошибка при запросе к DeepSeek: {str(e)}"
    
    return LLM_answer



    
def run():
    # если не нужно заново сортировать документы и отправлять их в qdrant, то нужно закоментирповать строчку ниже
    #initialize_rag(folder_path, company_name, departments_dict) 
    print(generate_answer_from_LLM(employee_query, employee_company, employee_department, employee_role))

run()