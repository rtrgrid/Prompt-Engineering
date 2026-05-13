from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.services.llm_service import GeminiService


@dataclass
class QueryAnswer:
    sql: str
    explanation: str
    rows: list[dict[str, Any]]
    columns: list[str]


class QueryService:
    def __init__(self) -> None:
        self.llm = GeminiService()

    def build_schema_description(self, tables: dict[str, pd.DataFrame]) -> str:
        lines = []
        for name, df in tables.items():
            cols = ', '.join([f'{c} ({str(df[c].dtype)})' for c in df.columns])
            lines.append(f'- {name}: {cols}')
        return '\n'.join(lines)

    def generate_sql(self, tables: dict[str, pd.DataFrame], question: str) -> dict:
        schema = self.build_schema_description(tables)
        llm_result = self.llm.generate_sql_from_question(schema, question)
        sql = (llm_result.get('sql') or '').strip()
        if sql:
            return llm_result

        fallback_sql, fallback_explanation = self._fallback_generate_sql(tables, question)
        if fallback_sql:
            return {'sql': fallback_sql, 'explanation': fallback_explanation}

        return {
            'sql': '',
            'explanation': llm_result.get('explanation') or fallback_explanation,
        }

    def answer_question(self, tables: dict[str, pd.DataFrame], question: str) -> QueryAnswer:
        result = self.generate_sql(tables, question)
        sql = (result.get('sql') or '').strip()
        explanation = result.get('explanation', '')

        if not sql:
            return QueryAnswer(sql='', explanation=explanation, rows=[], columns=[])

        execution = self.execute_sql_on_tables(tables, sql)
        if execution['ok']:
            if explanation:
                explanation = f"{explanation}\n\nExecuted locally against the stored CSV dataset."
            else:
                explanation = 'Executed locally against the stored CSV dataset.'
            return QueryAnswer(
                sql=sql,
                explanation=explanation,
                rows=execution['rows'],
                columns=execution['columns'],
            )

        if explanation:
            explanation = f"{explanation}\n\nLocal execution failed: {execution['error']}"
        else:
            explanation = f"Local execution failed: {execution['error']}"
        return QueryAnswer(sql=sql, explanation=explanation, rows=[], columns=[])

    def execute_sql_on_tables(self, tables: dict[str, pd.DataFrame], sql: str) -> dict[str, Any]:
        try:
            with sqlite3.connect(':memory:') as conn:
                for table_name, df in tables.items():
                    safe_df = df.copy()
                    for col in safe_df.columns:
                        if pd.api.types.is_datetime64_any_dtype(safe_df[col]):
                            safe_df[col] = safe_df[col].astype(str)
                    safe_df.to_sql(table_name, conn, index=False, if_exists='replace')
                result_df = pd.read_sql_query(sql, conn)
            return {
                'ok': True,
                'rows': result_df.to_dict(orient='records'),
                'columns': list(result_df.columns),
            }
        except Exception as exc:
            return {'ok': False, 'error': str(exc), 'rows': [], 'columns': []}

    def _fallback_generate_sql(self, tables: dict[str, pd.DataFrame], question: str) -> tuple[str, str]:
        question_clean = question.strip()
        lowered = question_clean.lower()

        if not question_clean:
            return '', 'Please enter a question about the selected dataset.'

        top_n = self._extract_top_n(lowered)
        fallback_message = 'Used a built-in local SQL fallback because Gemini is not configured.'

        aggregate_sql = self._top_count_query(tables, lowered, top_n)
        if aggregate_sql:
            return aggregate_sql, fallback_message

        numeric_column = self._match_numeric_column(tables, lowered)
        if numeric_column:
            table_name, column_name = numeric_column
            if any(word in lowered for word in ['average', 'avg', 'mean']):
                return f'SELECT AVG({column_name}) AS average_{column_name} FROM {table_name}', fallback_message
            if any(word in lowered for word in ['max', 'highest', 'largest']):
                return f'SELECT * FROM {table_name} ORDER BY {column_name} DESC LIMIT {top_n}', fallback_message
            if any(word in lowered for word in ['min', 'lowest', 'smallest']):
                return f'SELECT * FROM {table_name} ORDER BY {column_name} ASC LIMIT {top_n}', fallback_message

        inferred_numeric_column = self._infer_numeric_column_request(tables, lowered)
        if inferred_numeric_column:
            table_name, column_name = inferred_numeric_column
            if any(word in lowered for word in ['average', 'avg', 'mean']):
                return f'SELECT AVG({column_name}) AS average_{column_name} FROM {table_name}', fallback_message
            if any(word in lowered for word in ['max', 'highest', 'largest']):
                return f'SELECT * FROM {table_name} ORDER BY {column_name} DESC LIMIT {top_n}', fallback_message
            if any(word in lowered for word in ['min', 'lowest', 'smallest']):
                return f'SELECT * FROM {table_name} ORDER BY {column_name} ASC LIMIT {top_n}', fallback_message

        table_lookup = self._match_table_name(tables, lowered)
        if table_lookup:
            if any(word in lowered for word in ['count', 'how many', 'number of rows', 'total rows']):
                return f'SELECT COUNT(*) AS row_count FROM {table_lookup}', fallback_message
            return f'SELECT * FROM {table_lookup} LIMIT {top_n}', fallback_message

        available_tables = ', '.join(sorted(tables.keys()))
        return '', (
            'Gemini is not configured, and the local fallback could not confidently translate this question. '
            f'Try mentioning one of these tables directly: {available_tables}. '
            'Examples: "show employees", "count rows in projects", or "top 10 employees with highest number of projects".'
        )

    def _extract_top_n(self, lowered_question: str) -> int:
        match = re.search(r'top\s+(\d+)', lowered_question)
        if match:
            return max(1, int(match.group(1)))
        return 10

    def _top_count_query(self, tables: dict[str, pd.DataFrame], lowered_question: str, top_n: int) -> str:
        if not any(word in lowered_question for word in ['top', 'highest', 'most']):
            return ''
        if not any(word in lowered_question for word in ['number of', 'count', 'how many']):
            return ''

        entity_table = self._match_table_name(tables, lowered_question)
        if entity_table:
            join_table = self._find_join_table_for_entity(tables, entity_table, lowered_question)
            if join_table:
                entity_id_col = self._find_id_column(tables[entity_table], entity_table)
                join_entity_col = self._find_reference_column(tables[join_table], entity_table)
                related_col = self._find_related_label_column(tables[entity_table], entity_id_col)
                if entity_id_col and join_entity_col:
                    select_cols = [f'e.{entity_id_col} AS {entity_id_col}']
                    group_cols = [f'e.{entity_id_col}']
                    if related_col:
                        select_cols.append(f'e.{related_col} AS {related_col}')
                        group_cols.append(f'e.{related_col}')
                    count_alias = self._infer_count_alias(join_table, entity_table)
                    return (
                        f"SELECT {', '.join(select_cols)}, COUNT(j.{join_entity_col}) AS {count_alias} "
                        f"FROM {entity_table} e "
                        f"LEFT JOIN {join_table} j ON e.{entity_id_col} = j.{join_entity_col} "
                        f"GROUP BY {', '.join(group_cols)} "
                        f"ORDER BY {count_alias} DESC, e.{entity_id_col} ASC "
                        f"LIMIT {top_n}"
                    )

        for join_table, join_df in tables.items():
            if len(join_df.columns) < 2:
                continue
            fk_cols = [c for c in join_df.columns if c.endswith('_id')]
            if len(fk_cols) >= 2:
                left_col = fk_cols[0]
                left_table = self._table_name_from_fk(left_col, tables)
                if left_table and left_table in tables:
                    entity_id_col = self._find_id_column(tables[left_table], left_table)
                    label_col = self._find_related_label_column(tables[left_table], entity_id_col)
                    select_cols = [f'e.{entity_id_col} AS {entity_id_col}']
                    group_cols = [f'e.{entity_id_col}']
                    if label_col:
                        select_cols.append(f'e.{label_col} AS {label_col}')
                        group_cols.append(f'e.{label_col}')
                    count_alias = self._infer_count_alias(join_table, left_table)
                    return (
                        f"SELECT {', '.join(select_cols)}, COUNT(j.{left_col}) AS {count_alias} "
                        f"FROM {left_table} e "
                        f"LEFT JOIN {join_table} j ON e.{entity_id_col} = j.{left_col} "
                        f"GROUP BY {', '.join(group_cols)} "
                        f"ORDER BY {count_alias} DESC, e.{entity_id_col} ASC "
                        f"LIMIT {top_n}"
                    )
        return ''

    def _match_table_name(self, tables: dict[str, pd.DataFrame], lowered_question: str) -> str:
        candidates = []
        for table_name in tables:
            singular = table_name[:-1] if table_name.endswith('s') else table_name
            if table_name.lower() in lowered_question or singular.lower() in lowered_question:
                candidates.append(table_name)
        if not candidates:
            return ''
        return max(candidates, key=len)

    def _match_numeric_column(self, tables: dict[str, pd.DataFrame], lowered_question: str) -> tuple[str, str] | None:
        for table_name, df in tables.items():
            for column in df.columns:
                if column.lower() in lowered_question and pd.api.types.is_numeric_dtype(df[column]):
                    return table_name, column
        return None

    def _infer_numeric_column_request(self, tables: dict[str, pd.DataFrame], lowered_question: str) -> tuple[str, str] | None:
        keywords = {
            'salary': 'salary',
            'price': 'price',
            'cost': 'cost',
            'amount': 'amount',
            'score': 'score',
            'age': 'age',
            'count': 'count',
            'total': 'total',
            'budget': 'budget',
        }
        for keyword, column_hint in keywords.items():
            if keyword not in lowered_question:
                continue
            for table_name, df in tables.items():
                for column in df.columns:
                    if column_hint in column.lower() and pd.api.types.is_numeric_dtype(df[column]):
                        return table_name, column
        return None

    def _find_join_table_for_entity(self, tables: dict[str, pd.DataFrame], entity_table: str, lowered_question: str) -> str:
        entity_singular = entity_table[:-1] if entity_table.endswith('s') else entity_table
        for table_name, df in tables.items():
            if table_name == entity_table:
                continue
            columns = set(df.columns)
            expected_fk = f'{entity_singular}_id'
            if expected_fk in columns:
                other_words = [
                    w for w in re.findall(r'[a-z_]+', lowered_question)
                    if w not in {entity_table.lower(), entity_singular.lower(), 'top', 'highest', 'most', 'number', 'count', 'of', 'with', 'the'}
                ]
                if any(word in table_name.lower() for word in other_words):
                    return table_name
        for table_name, df in tables.items():
            if table_name == entity_table:
                continue
            expected_fk = f'{entity_singular}_id'
            if expected_fk in set(df.columns):
                return table_name
        return ''

    def _find_id_column(self, df: pd.DataFrame, table_name: str) -> str:
        singular = table_name[:-1] if table_name.endswith('s') else table_name
        preferred = [f'{singular}_id', 'id']
        for col in preferred:
            if col in df.columns:
                return col
        for col in df.columns:
            if col.endswith('_id'):
                return col
        return df.columns[0] if len(df.columns) else ''

    def _find_reference_column(self, df: pd.DataFrame, entity_table: str) -> str:
        singular = entity_table[:-1] if entity_table.endswith('s') else entity_table
        preferred = f'{singular}_id'
        if preferred in df.columns:
            return preferred
        for col in df.columns:
            if col.endswith('_id'):
                return col
        return ''

    def _find_related_label_column(self, df: pd.DataFrame, id_col: str) -> str:
        preferred_names = ['name', 'title', 'full_name', 'department_name', 'project_name']
        for col in preferred_names:
            if col in df.columns and col != id_col:
                return col
        for col in df.columns:
            if col != id_col and df[col].dtype == object:
                return col
        return ''

    def _infer_count_alias(self, join_table: str, entity_table: str) -> str:
        cleaned = join_table.replace(entity_table, '').strip('_')
        if cleaned:
            return f'{cleaned}_count'
        return 'related_count'

    def _table_name_from_fk(self, fk_column: str, tables: dict[str, pd.DataFrame]) -> str:
        base = fk_column[:-3] if fk_column.endswith('_id') else fk_column
        plural = f'{base}s'
        if plural in tables:
            return plural
        if base in tables:
            return base
        for table_name in tables:
            if table_name.rstrip('s') == base:
                return table_name
        return ''
