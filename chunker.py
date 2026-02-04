import hashlib
import pandas as pd
from chonkie import SentenceChunker, CodeChunker, TableChunker, MarkdownChef, RecursiveChunker
import os

FILE_TYPE_CONFIG = {
    "txt": {"type": "document", "language": None},
    "py": {"type": "code", "language": "python"},
    "js": {"type": "code", "language": "javascript"},
    "ts": {"type": "code", "language": "typescript"},
    "java": {"type": "code", "language": "java"},
    "cpp": {"type": "code", "language": "cpp"},
    "c": {"type": "code", "language": "c"},
    "go": {"type": "code", "language": "go"},
    "md": {"type": "markdown", "language": None},
    "csv": {"type": "table", "language": None},
    "xlsx": {"type": "table", "language": None},
}

MAX_CHUNK_CHARS = 512
CHUNK_OVERLAP = 100

chunker = SentenceChunker(chunk_size=512, chunk_overlap=100, tokenizer="character")
chunker_code = CodeChunker(chunk_size=512, tokenizer="character", language='python')
chunker_table = TableChunker(tokenizer="row", chunk_size=2)
chef = MarkdownChef()


def clean_markdown_table(markdown_table: str) -> str:
    lines = markdown_table.split('\n')
    cleaned_lines = []
    
    for line in lines:
        # Для строк-разделителей - упрощаем, но сохраняем
        if line.strip().startswith('|') and all(c in '|:- ' for c in line):
            # Считаем количество ячеек (по количеству |)
            cells_count = line.count('|') - 1
            simplified_separator = '|' + '|'.join(['---'] * cells_count) + '|'
            cleaned_lines.append(simplified_separator)
        
        # Для обычных строк таблицы - удаляем лишние пробелы вокруг |
        elif line.strip().startswith('|'):
            # Разбиваем по |, удаляем пробелы в каждой ячейке, собираем обратно
            cells = [cell.strip() for cell in line.split('|')]
            cleaned_line = '|' + '|'.join(cells) + '|'
            if cleaned_line:
                cleaned_lines.append(cleaned_line)
        elif line.strip():  # Если это не пустая строка и не таблица
            cleaned_lines.append(line)
    
    return '\n'.join(cleaned_lines)


def split_text_into_chunks(text: str, max_chars: int = MAX_CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list:

    if not text:
        return []

    text = str(text)
    if len(text) <= max_chars:
        return [text]

    parts = []
    lines = text.splitlines(keepends=True)
    buffer = ""

    def flush_buffer():
        nonlocal buffer
        if buffer:
            parts.append(buffer)
            buffer = ""

    for line in lines:
        if len(buffer) + len(line) <= max_chars:
            buffer += line
        else:
            flush_buffer()
            if len(line) <= max_chars:
                buffer = line
            else:
                start = 0
                line_len = len(line)
                while start < line_len:
                    end = start + max_chars
                    part = line[start:end]
                    parts.append(part)
                    if overlap and end < line_len:
                        start = end - overlap
                    else:
                        start = end
                buffer = ""

    flush_buffer()
    return parts


def detect_file_type(filename: str) -> tuple:
    expansion = filename.split('.')[-1].lower()
    return FILE_TYPE_CONFIG.get(expansion, {"type": None, "language": None}), expansion



# универсальная функция, для чанкирования
def create_chunks(file_path: str, metadata: dict) -> list:
    chunks_with_metadata = []

    if not os.path.exists(file_path):
        return chunks_with_metadata
    
    filename = metadata.get('filename', os.path.basename(file_path))
    file_type_info, form = detect_file_type(filename)
    file_type = file_type_info.get('type')
    language = file_type_info.get('language')

    # выбираем подходящий чанкер
    if file_type == "code":
        with open(file_path, 'r', encoding='utf-8') as f:
            code_content = f.read()
        chunker_code = CodeChunker(chunk_size=MAX_CHUNK_CHARS, tokenizer="character", language=language)
        chunks = chunker_code.chunk(code_content)

    elif file_type == "table":
        try:
            if form == "csv":
                df = None
                delimiters = [',', ';', '\t', '|']
                
                for encoding in ['utf-8', 'cp1251', 'windows-1251', 'latin1']:
                    for delimiter in delimiters:
                        try:
                            df = pd.read_csv(file_path, encoding=encoding, delimiter=delimiter)
                            if len(df.columns) > 1:
                                break
                        except (UnicodeDecodeError, pd.errors.ParserError):
                            continue
                        except Exception:
                            continue
                    if df is not None and len(df.columns) > 1:
                        break
                
                if df is None or len(df.columns) == 1:
                    try:
                        df = pd.read_csv(file_path, encoding='utf-8', sep=None, engine='python')
                    except:
                        pass
                
                if df is None or len(df.columns) == 1:
                    print(f"Ошибка: невозможно прочитать CSV файл {file_path}")
                    return chunks_with_metadata
            else:  # Excel
                df = pd.read_excel(file_path)
            
            markdown_table_str = df.to_markdown(index=False)
            markdown_table_str = clean_markdown_table(markdown_table_str)  # Очищаем от визуального форматирования
            chunks = chunker_table.chunk(markdown_table_str)
        except Exception as e:
            print(f"Ошибка чтения таблицы {file_path}: {e}")
            return chunks_with_metadata

    elif file_type == "markdown":
        try:
            doc = chef.process(file_path)
            all_chunks = []
            
            if doc.tables:
                for table in doc.tables:
                    cleaned_table = clean_markdown_table(table.content)  # Очищаем от визуального форматирования
                    table_chunks = chunker_table.chunk(cleaned_table)
                    for chunk in table_chunks:
                        chunk.text = f"[TABLE]\n{chunk.text}"
                    all_chunks.extend(table_chunks)
            
            if doc.code:
                code_chunker = CodeChunker(chunk_size=MAX_CHUNK_CHARS, tokenizer="character", language=language)
                
                for code_block in doc.code:
                    code_chunks = code_chunker.chunk(code_block.content)
                    for chunk in code_chunks:
                        chunk.text = f"[CODE:{language}]\n{chunk.text}"
                    all_chunks.extend(code_chunks)
            
            if doc.chunks:
                text_chunker = RecursiveChunker(chunk_size=500, chunk_overlap=50)
                
                for text_block in doc.chunks:
                    text_chunks = text_chunker.chunk(text_block.text)
                    for chunk in text_chunks:
                        chunk.text = f"[TEXT]\n{chunk.text}"
                    all_chunks.extend(text_chunks)
            
            chunks = all_chunks  
        
        except Exception as e:
            print(f"Ошибка обработки markdown {file_path}: {e}")
            return chunks_with_metadata
    
    else:
        with open(file_path, 'r', encoding='utf-8') as f:
            text_content = f.read()
        chunks = chunker.chunk(text_content)



    processed_texts = []
    for chunk_obj in chunks:
        chunk_text = chunk_obj.text if hasattr(chunk_obj, 'text') else str(chunk_obj)
        parts = split_text_into_chunks(chunk_text, MAX_CHUNK_CHARS, CHUNK_OVERLAP)
        processed_texts.extend(parts)

    total = len(processed_texts)
    for i, text_piece in enumerate(processed_texts):
        chunk_hash = hashlib.md5(f"{metadata.get('filename', '')}_{i}".encode()).hexdigest()

        chunk_metadata = {
            **metadata,
            "chunk_index": i,
            "total_chunks": total,
            "file_type": file_type
        }

        chunks_with_metadata.append({
            "id": chunk_hash,
            "text": text_piece,
            "metadata": chunk_metadata
        })

    return chunks_with_metadata