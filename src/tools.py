import sqlite3
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from reward import execute_sql_safely



from typing import Optional
from concurrent.futures import TimeoutError

# Ваша исходная функция (предполагается, что она уже определена)
# def execute_sql_safely(db_path: str, sql: str, timeout_sec: float = 2.0) -> tuple:
#     ...

def get_first_three_rows(db_path: str, sql: str) -> str:
    """Выполняет SQL-запрос и возвращает только первые 3 строки результата.

    Args:
        db_path: Путь к файлу базы данных SQLite.
        sql: SQL-запрос для выполнения (должен быть read-only).

    Returns:
        Строковое представление первых трёх строк результата или сообщение об ошибке.
    """
    result, error = execute_sql_safely(db_path, sql)
    if error:
        return f"Ошибка выполнения запроса: {error}"
    if result is None:
        return "Запрос не вернул данных."
    # Ограничиваем вывод тремя строками
    first_three = result[:3]
    return str(first_three)


def check_sql_correctness(db_path: str, sql: str) -> str:

    """Проверяет корректность SQL-запроса без его фактического выполнения.

    Использует команду EXPLAIN для валидации синтаксиса и семантики запроса.
    Запрос должен быть read-only (SELECT и т.п.).

    Args:
        db_path: Путь к файлу базы данных SQLite.
        sql: SQL-запрос для проверки.

    Returns:
        Сообщение "SQL корректен" при успехе или текст ошибки.
    """
    # EXPLAIN анализирует запрос и возвращает план выполнения, не выполняя его.
    explain_sql = f"EXPLAIN {sql}"
    result, error = execute_sql_safely(db_path, explain_sql)
    if error:
        return f"SQL некорректен: {error}"
    return "SQL корректен"