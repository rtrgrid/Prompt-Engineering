from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field


class ColumnSchema(BaseModel):
    name: str
    data_type: str
    nullable: bool = True
    primary_key: bool = False
    unique: bool = False
    default: Optional[str] = None
    references_table: Optional[str] = None
    references_column: Optional[str] = None
    raw_definition: Optional[str] = None


class TableSchema(BaseModel):
    name: str
    columns: list[ColumnSchema] = Field(default_factory=list)
    primary_keys: list[str] = Field(default_factory=list)
    foreign_keys: list[dict[str, str]] = Field(default_factory=list)


class GenerationRequest(BaseModel):
    ddl_text: str
    instructions: str = ''
    rows_per_table: int = 100
    temperature: float = 0.3


class DatasetManifest(BaseModel):
    dataset_id: str
    created_at: str
    source_name: str
    instructions: str
    rows_per_table: int
    tables: list[str]
    files: dict[str, str]


class QueryResult(BaseModel):
    sql: str
    rows: list[dict[str, Any]]
    columns: list[str]
    explanation: str = ''
