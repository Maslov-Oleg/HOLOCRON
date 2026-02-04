import json
import os
from core import read_text_for_rag

# Параметры для тестирования
company_name = "техностайл"
folder_path = "./documents/1221390178"
departments_dict = {
    "Администрация": ["Админ"],
    "Отдел разработки": ["Backend-разработчик", "Frontend-разработчик", "Мобильный разработчик"],
    "Отдел аналитики": ["бизнес аналитик", "аналитик аудитории и взаимодействия с ней"],
    "Отдел hr": ["hr менеджер", "коуч"]
}


def print_chunks_with_metadata(chunks: list):
    """
    Выводит все чанки с их метаданными в удобном формате
    """
    print("\n" + "="*100)
    print(f"ОБЩАЯ ИНФОРМАЦИЯ")
    print("="*100)
    print(f"Всего чанков: {len(chunks)}\n")

    for idx, chunk in enumerate(chunks, 1):
        print("\n" + "-"*100)
        print(f"ЧАНК #{idx}")
        print("-"*100)
        
        # ID
        print(f"ID: {chunk.get('id', 'N/A')}")
        
        # Метаданные
        metadata = chunk.get('metadata', {})
        print(f"\nМЕТАДАННЫЕ:")
        for key, value in metadata.items():
            print(f"  {key}: {value}")
        
        # Текст чанка
        text = chunk.get('text', '')
        print(f"\nТЕКСТ ЧАНКА (длина: {len(text)} символов):")
        print("-" * 100)
        print(text[:1000] if len(text) > 1000 else text)
        if len(text) > 1000:
            print(f"\n... [текст сокращен, всего {len(text)} символов]")
        print("-" * 100)


def save_chunks_to_json(chunks: list, output_file: str = "chunks_output.json"):

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print(f"\n✓ Чанки сохранены в файл: {output_file}")


def main():
    try:
        print(f"🔄 Начинаю обработку документов из папки: {folder_path}")
        print(f"   Компания: {company_name}")
        print(f"   Отделы: {list(departments_dict.keys())}\n")

        # Получаем чанки с метаданными
        chunks = read_text_for_rag(
            folder_path=folder_path,
            company_name=company_name,
            departments_dict=departments_dict
        )

        print_chunks_with_metadata(chunks)

        save_chunks_to_json(chunks)


        print("\n" + "="*100)
        print("СТАТИСТИКА")
        print("="*100)
        print(f"Всего чанков: {len(chunks)}")
        

        files_stat = {}
        for chunk in chunks:
            filename = chunk.get('metadata', {}).get('filename', 'unknown')
            if filename not in files_stat:
                files_stat[filename] = 0
            files_stat[filename] += 1
        
        print(f"\nЧанки по файлам:")
        for filename, count in files_stat.items():
            print(f"  {filename}: {count} чанков")
        
        # Статистика по отделам
        departments_stat = {}
        for chunk in chunks:
            depts = chunk.get('metadata', {}).get('departments', [])
            for dept in depts:
                if dept not in departments_stat:
                    departments_stat[dept] = 0
                departments_stat[dept] += 1
        
        print(f"\nЧанки по отделам:")
        for dept, count in departments_stat.items():
            print(f"  {dept}: {count} чанков")

    except Exception as e:
        print(f"❌ Ошибка при обработке документов: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
