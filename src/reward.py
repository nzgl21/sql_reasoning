import itertools
from pathlib import Path
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from typing import Any

import sqlglot

from config import PROJECT_PATH


def to_text(completion: Any) -> str:
    """Извлекает строку, если ответ пришел в чат-формате [{'role': ..., 'content': ...}]."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        if len(completion) > 0 and isinstance(completion[0], dict) and "content" in completion[0]:
            return completion[-1]["content"]
        return " ".join(str(c) for c in completion)
    if isinstance(completion, dict) and "content" in completion:
        return completion["content"]
    return str(completion)


def extract_sql_from_completion(text: str) -> str:
    """Извлекает SQL-запрос из текста ответа модели."""
    # 1. Поиск блока ```sql ... ```
    match = re.search(r"```sql\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()

    # 2. Если блока нет, берем текст после закрывающего тега </think>
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()

    # 3. Убираем случайные другие кодовые блоки ``` ... ```
    text = re.sub(r"^```\s*|\s*```$", "", text.strip())
    return text.strip()


def execute_sql_safely(
    db_path: Path | str, sql: str, timeout_sec: float = 2.0
) -> tuple[list[tuple] | None, str | None]:
    """Безопасно выполняет SQL-запрос в базе SQLite (Read-Only + таймаут)."""
    db_path = str(db_path)

    def _run():
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
            cursor = conn.cursor()
            cursor.execute(sql)
            return cursor.fetchall()

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_run)
        try:
            return future.result(timeout=timeout_sec), None
        except TimeoutError:
            return None, "Query Timeout"
        except Exception as e:
            return None, str(e)


def match_results(pred_rows: list[tuple], gold_rows: list[tuple]) -> bool:
    """Сравнивает результаты запроса с учетом подмножества или перестановки столбцов.
    
    Возвращает True (1 балл), если:
    1. Результаты полностью совпадают.
    2. В ответе модели не все столбцы (столбцы модели - подмножество эталона).
    3. В ответе модели есть лишние столбцы (эталон - подмножество модели).
    4. Столбцы совпадают, но перепутан их порядок.
    """
    if not pred_rows or not gold_rows:
        return pred_rows == gold_rows

    # Число строк должно совпадать (выборка сущностей верна)
    if len(pred_rows) != len(gold_rows):
        return False

    # 1. Быстрое точное совпадение
    if set(pred_rows) == set(gold_rows):
        return True

    pred_cols = len(pred_rows[0])
    gold_cols = len(gold_rows[0])

    # 2. Модель вернула НЕ ВСЕ столбцы (pred_cols < gold_cols)
    if pred_cols < gold_cols:
        pred_set = set(pred_rows)
        for indices in itertools.permutations(range(gold_cols), pred_cols):
            projected_gold = {tuple(row[i] for i in indices) for row in gold_rows}
            if projected_gold == pred_set:
                return True

    # 3. Модель вернула лишние столбцы (pred_cols > gold_cols)
    elif pred_cols > gold_cols:
        gold_set = set(gold_rows)
        for indices in itertools.permutations(range(pred_cols), gold_cols):
            projected_pred = {tuple(row[i] for i in indices) for row in pred_rows}
            if projected_pred == gold_set:
                return True

    # 4. Количество столбцов одинаковое, но перепутан порядок
    else:
        gold_set = set(gold_rows)
        for indices in itertools.permutations(range(pred_cols)):
            projected_pred = {tuple(row[i] for i in indices) for row in pred_rows}
            if projected_pred == gold_set:
                return True

    return False


import re
from typing import Any
from pathlib import Path

def _extract_message_text(msg: dict) -> str:
    """Склеивает content и tool_calls сообщения в текст для анализа."""
    parts = []
    content = msg.get("content")
    if content:
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(block.get("text", ""))
                elif isinstance(block, str):
                    parts.append(block)
    # tool_calls тоже добавляем — вдруг модель не написала финальный SQL,
    # но хотя бы сделала корректный вызов
    for tc in (msg.get("tool_calls") or []):
        fn = tc.get("function", {}) if isinstance(tc, dict) else {}
        args = fn.get("arguments")
        if isinstance(args, str):
            parts.append(args)
        elif isinstance(args, dict):
            import json
            parts.append(json.dumps(args, ensure_ascii=False))
    return "\n".join(parts)


def extract_final_sql(completion: Any) -> str | None:
    """Извлекает финальный SQL из последнего assistant-сообщения без tool_calls.
    
    Поддерживает:
    - completion как str (без tools)
    - completion как list[dict] (с tools)
    - блоки ```sql ... ```, ``` ... ```, inline `...`
    """
    # --- 1. Определяем "финальный текст" ---
    text = None
    
    if isinstance(completion, str):
        text = completion
    elif isinstance(completion, list):
        # Идём с конца: ищем последнее assistant-сообщение БЕЗ tool_calls
        for msg in reversed(completion):
            if not isinstance(msg, dict):
                continue
            if msg.get("role") != "assistant":
                continue
            if msg.get("tool_calls"):
                continue  # это промежуточный шаг, пропускаем
            text = _extract_message_text(msg)
            if text and text.strip():
                break
        # Если не нашли — траектория не дошла до финального ответа
        if not text or not text.strip():
            return None
    else:
        return None

    # --- 2. Извлекаем SQL ---
    # Приоритет 1: ```sql ... ```
    m = re.search(r"```sql\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        sql = m.group(1).strip()
        if sql:
            return _clean_sql(sql)
    
    # Приоритет 2: ``` ... ```
    m = re.search(r"```\s*(.*?)```", text, re.DOTALL)
    if m:
        sql = m.group(1).strip()
        if sql and sql.upper().lstrip().startswith(("SELECT", "WITH")):
            return _clean_sql(sql)
    
    # Приоритет 3: inline `...`
    for m in re.finditer(r"`([^`\n]+)`", text):
        cand = m.group(1).strip()
        if cand.upper().lstrip().startswith(("SELECT", "WITH")):
            return _clean_sql(cand)
    
    return None


def _clean_sql(sql: str) -> str:
    """Убирает trailing ';' и лишние пробелы/переносы."""
    sql = sql.strip()
    while sql.endswith(";"):
        sql = sql[:-1].rstrip()
    return sql


def execution_reward(
    completions: list[Any],
    query: list[str],
    db_id: list[str],
    **kwargs,
) -> list[float]:
    """Награда за корректное выполнение SQL на реальной базе SQLite.
    
    Корректность определяется сравнением результатов выполнения (а не текста)
    предсказанного и эталонного запросов.
    """
    database_dir = PROJECT_PATH / "data" / "raw" / "spider_data" / "database"
    rewards: list[float] = []
    
    for completion, gold_sql, d_id in zip(completions, query, db_id):
        # 1. Извлекаем SQL из финального ответа
        pred_sql = extract_final_sql(completion)
        if not pred_sql:
            rewards.append(0.0)
            continue
        print(pred_sql, gold_sql)
        # 2. Проверяем существование базы
        db_path = database_dir / d_id / f"{d_id}.sqlite"
        if not db_path.exists():
            rewards.append(0.0)
            continue
        
        # 3. Выполняем эталон
        gold_res, gold_err = execute_sql_safely(db_path, gold_sql)
        if gold_err is not None:
            rewards.append(0.0)
            continue
        
        # 4. Выполняем предсказание
        pred_res, pred_err = execute_sql_safely(db_path, pred_sql)
        if pred_err is not None:
            rewards.append(0.0)
            continue
        
        # 5. Сравниваем результаты
        if match_results(pred_res, gold_res):
            rewards.append(1.0)
        else:
            rewards.append(0.0)
    
    return rewards

def format_reward(completions: list[Any], **kwargs) -> list[float]:
    """Награда за соблюдение формата рассуждений (<think>...</think> и ```sql...```)."""
    rewards = []
    pattern = r"```sql.*?```"
    for completion in completions:
        raw_text = to_text(completion)
        if re.search(pattern, raw_text.strip(), re.DOTALL):
            rewards.append(0.2)
        else:
            rewards.append(0.0)
    return rewards


def syntax_reward(completions: list[Any], **kwargs) -> list[float]:
    """Награда за синтаксическую валидность SQL-запроса через sqlglot."""
    rewards = []
    for completion in completions:
        raw_text = to_text(completion)
        pred_sql = extract_sql_from_completion(raw_text)
        try:
            sqlglot.parse_one(pred_sql)
            rewards.append(0.1)
        except Exception as e:
            rewards.append(0.0)
    return rewards