import os
import shutil
import zipfile
from docx import Document
from pdfminer.high_level import extract_text


# !Использовать публичные функции для вызова в других файлах


def pdf_to_txt(pdf_path) -> str:
    try:
        text = extract_text(pdf_path)
        return text if text else ""
    except Exception as e:
        print(f'Ошибка конвертации PDF: {e}')
        return ""

def docx_to_txt(docx_path) -> str:
    try:
        doc = Document(docx_path)
        lines = []

        for para in doc.paragraphs:
            # получаем текст абзаца
            text = para.text
            if not text: # абзац пустой
                lines.append("")
            elif not text.strip(): # абзац только из пробельных символов
                lines.append("")
            else:
                lines.append(text.rstrip)
        
        text = "\n".join(lines)
        # сжимаем множественные пустые строки до 1
        import re
        text = re.sub(r'(\n\s*){2,}', '\n\n', text)

        # Убираем возможные пробелы в пустых строках
        lines = text.split('\n')
        cleaned_lines = []
        for line in lines:
            if line.strip() == "":  # Если строка пустая или состоит из пробелов
                cleaned_lines.append("")
            else:
                cleaned_lines.append(line)

        text = "\n".join(cleaned_lines)

        return text.strip('\n') if text else ""
    except Exception as e:
        print(f"Ошибка конвертации DOCX: {e}")
        return ""


def save_txt(text, txt_path):
    try:
        os.makedirs(os.path.dirname(txt_path), exist_ok=True)
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(text)
        return True
    except Exception as e:
        print(f"Ошибка сохранения TXT: {e}")
        return False

# распаковка ZIP архива
def extract_zip(archive_path: str, extract_to: str) -> List[str]:
    extracted_files = []

    try:
        os.makedirs(extract_to, exist_ok=True)

        with zipfile.ZipFile(archive_path, 'r') as zip_ref:
            # Получаем список всех файлов в архиве
            file_list = zip_ref.namelist()
            print(f"Файлов в ZIP архиве: {len(file_list)}")

            # Извлекаем все файлы
            zip_ref.extractall(extract_to)

            # Получаем пути к файлам
            for filename in file_list:
                full_path = os.path.join(extract_to, filename)
                if os.path.isfile(full_path):  # Только файлы, не папки
                    extracted_files.append(full_path)

        print(f"Успешно распаковано файлов: {len(extracted_files)}")
        return extracted_files

    except zipfile.BadZipFile:
        print(f"Ошибка: архив {archive_path} поврежден или не является ZIP файлом")
        return []
    except Exception as e:
        print(f"Ошибка при распаковке ZIP: {e}")
        return []


# конвертируем файл в txt. Внутренния функция
def convert_file_to_txt(file_path: str, target_dir: str):
    try:
        if not os.path.exists(file_path):
            print(f"Файл не существует: {file_path}")
            return "", False

        filename = os.path.basename(file_path)
        name_without_ext = os.path.splitext(filename)[0]

        # создаем безопасное имя файла
        safe_name = "".join(c for c in name_without_ext if c.isalnum() or c in (' ', '-', '_')).rstrip()
        if not safe_name:
            safe_name = "document"

        txt_path = os.path.join(target_dir, f"{safe_name}.txt")

        # конвертируем файл, в зависимости от его типа
        if filename.lower().endswith('.pdf'):
            text = pdf_to_txt(file_path)
        elif filename.lower().endswith('.docx'):
            text = docx_to_txt(file_path)
        elif filename.lower().endswith('.txt'):
            # просто читаем TXT файл
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                text = f.read()
        else:
            print(f"Неподдерживаемый формат: {filename}")
            return "", False

        # проверяем, что текст не пустой
        if not text or len(text.strip()) < 3:  # минимум 3 символа
            print(f"Файл слишком короткий: {filename}")
            return "", False


        if save_txt(text, txt_path):
            return txt_path, True
        else:
            return "", False

    except Exception as e:
        print(f"Ошибка конвертации {file_path}: {e}")
        return "", False


# распаковка + конвертация ZIP архива. Внутрення функция
def process_zip_archive(zip_path: str, user_dir: str) -> List[str]:
    print(f"Обработка ZIP архива: {zip_path}")

    # Создаем временные папки
    temp_dir = os.path.join(user_dir, "temp_extract")
    txt_dir = os.path.join(user_dir, "converted_txt")

    # Очищаем старые папки, если есть
    for dir_path in [temp_dir, txt_dir]:
        if os.path.exists(dir_path):
            try:
                shutil.rmtree(dir_path)
            except:
                pass
        os.makedirs(dir_path, exist_ok=True)

    # Распаковываем архив
    extracted_files = extract_zip(zip_path, temp_dir)

    if not extracted_files:
        print("Не удалось распаковать архив или архив пустой")
        # Удаляем временную папку
        try:
            shutil.rmtree(temp_dir)
        except:
            pass
        return []

    print(f"Найдено файлов после распаковки: {len(extracted_files)}")

    # Конвертируем файлы
    txt_files = []
    supported_formats = ('.pdf', '.docx', '.txt')

    for file_path in extracted_files:
        file_ext = os.path.splitext(file_path)[1].lower()

        if file_ext in supported_formats:
            txt_path, success = convert_file_to_txt(file_path, txt_dir)
            if success:
                txt_files.append(txt_path)
                print(f"Успешно конвертирован: {os.path.basename(file_path)}")
            else:
                print(f"Не удалось конвертировать: {os.path.basename(file_path)}")
        else:
            print(f"Пропущен неподдерживаемый формат: {file_ext}")

    # Очищаем временную папку
    try:
        shutil.rmtree(temp_dir)
    except:
        pass

    print(f"Обработка завершена. Получено TXT файлов: {len(txt_files)}")
    return txt_files



# публичная функция для работы с посторонними файлами
def convert_to_txt(source_path: str, target_dir: str):
    return convert_file_to_txt(source_path, target_dir)

# публичная функция для обработки архива
def process_archive(archive_path: str, user_dir: str) -> List[str]:
    if not archive_path.lower().endswith('.zip'):
        print(f"Поддерживаются только ZIP архивы. Получен: {archive_path}")
        return []

    return process_zip_archive(archive_path, user_dir)