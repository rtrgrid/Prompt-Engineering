from __future__ import annotations

import re
from collections import OrderedDict

from src.models import ColumnSchema, TableSchema


class DDLParser:
    create_table_pattern = re.compile(
        r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([\w\.\"]+)\s*\((.*?)\);",
        re.IGNORECASE | re.DOTALL,
    )

    def parse(self, ddl_text: str) -> list[TableSchema]:
        cleaned_ddl = self._remove_sql_comments(ddl_text)
        tables: list[TableSchema] = []
        for raw_table_name, body in self.create_table_pattern.findall(cleaned_ddl):
            table_name = self._normalize_identifier(raw_table_name)
            entries = self._split_definitions(body)
            columns = OrderedDict()
            table_primary_keys: list[str] = []
            foreign_keys: list[dict[str, str]] = []

            for entry in entries:
                clean = entry.strip().rstrip(',')
                if not clean:
                    continue
                upper = clean.upper()
                if upper.startswith(('CONSTRAINT', 'PRIMARY KEY', 'FOREIGN KEY', 'UNIQUE')):
                    self._apply_table_constraint(clean, columns, table_primary_keys, foreign_keys)
                else:
                    col = self._parse_column(clean)
                    if not col.name or col.name.startswith('--'):
                        continue
                    columns[col.name] = col
                    if col.primary_key and col.name not in table_primary_keys:
                        table_primary_keys.append(col.name)
                    if col.references_table:
                        foreign_keys.append(
                            {
                                'column': col.name,
                                'references_table': col.references_table,
                                'references_column': col.references_column or 'id',
                            }
                        )

            for pk in table_primary_keys:
                if pk in columns:
                    columns[pk].primary_key = True
                    columns[pk].nullable = False

            tables.append(
                TableSchema(
                    name=table_name,
                    columns=list(columns.values()),
                    primary_keys=table_primary_keys,
                    foreign_keys=foreign_keys,
                )
            )
        return tables

    def _remove_sql_comments(self, ddl_text: str) -> str:
        ddl_text = re.sub(r'/\*.*?\*/', '', ddl_text, flags=re.DOTALL)
        ddl_text = re.sub(r'--.*?$', '', ddl_text, flags=re.MULTILINE)
        return ddl_text

    def _normalize_identifier(self, value: str) -> str:
        return value.replace('"', '').split('.')[-1].strip()

    def _split_definitions(self, body: str) -> list[str]:
        parts, current, depth = [], [], 0
        for char in body:
            if char == '(':
                depth += 1
            elif char == ')':
                depth -= 1
            if char == ',' and depth == 0:
                parts.append(''.join(current))
                current = []
            else:
                current.append(char)
        if current:
            parts.append(''.join(current))
        return parts

    def _parse_column(self, definition: str) -> ColumnSchema:
        cleaned = definition.strip()
        name_match = re.match(r'^"?([\w]+)"?', cleaned)
        name = name_match.group(1) if name_match else ''
        type_match = re.match(r'^["\w]+\s+([\w]+(?:\s*\([^)]*\))?)', cleaned, re.IGNORECASE)
        data_type = type_match.group(1) if type_match else 'TEXT'
        upper = cleaned.upper()
        nullable = 'NOT NULL' not in upper
        primary_key = 'PRIMARY KEY' in upper
        unique = 'UNIQUE' in upper
        default_match = re.search(r'DEFAULT\s+([^\s,]+)', cleaned, re.IGNORECASE)
        ref_match = re.search(r'REFERENCES\s+([\w\.\"]+)\s*\(([^)]+)\)', cleaned, re.IGNORECASE)
        references_table = None
        references_column = None
        if ref_match:
            references_table = self._normalize_identifier(ref_match.group(1))
            references_column = ref_match.group(2).replace('"', '').strip()
        return ColumnSchema(
            name=name,
            data_type=data_type,
            nullable=nullable,
            primary_key=primary_key,
            unique=unique,
            default=default_match.group(1) if default_match else None,
            references_table=references_table,
            references_column=references_column,
            raw_definition=definition,
        )

    def _apply_table_constraint(
        self,
        definition: str,
        columns: OrderedDict,
        primary_keys: list[str],
        foreign_keys: list[dict[str, str]],
    ) -> None:
        pk_match = re.search(r'PRIMARY\s+KEY\s*\(([^)]+)\)', definition, re.IGNORECASE)
        if pk_match:
            for col in [c.strip().replace('"', '') for c in pk_match.group(1).split(',')]:
                if col not in primary_keys:
                    primary_keys.append(col)
            return

        fk_match = re.search(
            r'FOREIGN\s+KEY\s*\(([^)]+)\)\s*REFERENCES\s+([\w\.\"]+)\s*\(([^)]+)\)',
            definition,
            re.IGNORECASE,
        )
        if fk_match:
            local_col = fk_match.group(1).replace('"', '').strip()
            ref_table = self._normalize_identifier(fk_match.group(2))
            ref_col = fk_match.group(3).replace('"', '').strip()
            foreign_keys.append(
                {
                    'column': local_col,
                    'references_table': ref_table,
                    'references_column': ref_col,
                }
            )
            if local_col in columns:
                columns[local_col].references_table = ref_table
                columns[local_col].references_column = ref_col
