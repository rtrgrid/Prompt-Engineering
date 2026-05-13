from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

try:
    from google import genai
    from google.genai import types
except Exception:  # pragma: no cover
    genai = None
    types = None

try:
    from langfuse import Langfuse
except Exception:  # pragma: no cover
    Langfuse = None

from src.config import settings


PLACEHOLDER_FRAGMENTS = {
    'your-gcp-project-id',
    'your-langfuse-public-key',
    'your-langfuse-secret-key',
    'your-project-id',
    'changeme',
}


class GeminiService:
    def __init__(self) -> None:
        self.client = None
        self.langfuse = None
        self.credentials_path = os.getenv('GOOGLE_APPLICATION_CREDENTIALS', '')
        self.gemini_ready = self._validate_gemini_config()
        self.langfuse_ready = self._validate_langfuse_config()

        if genai and self.gemini_ready:
            self.client = genai.Client(
                vertexai=settings.google_genai_use_vertexai,
                project=settings.google_cloud_project,
                location=settings.google_cloud_location,
            )
        if Langfuse and self.langfuse_ready:
            self.langfuse = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host,
            )

    def is_available(self) -> bool:
        return self.client is not None and self.gemini_ready

    def availability_reason(self) -> str:
        if self.is_available():
            return 'Gemini is configured and ready.'
        project = settings.google_cloud_project or '<missing>'
        cred = self.credentials_path or '<missing>'
        return (
            'Gemini is not configured for local use yet. '
            f'GOOGLE_CLOUD_PROJECT={project}, GOOGLE_APPLICATION_CREDENTIALS={cred}. '
            'Use a real GCP project id and a valid local service-account JSON path.'
        )

    def suggest_column_strategies(self, schema_summary: str, instructions: str, temperature: float = 0.3) -> dict[str, Any]:
        if not self.is_available():
            return {}

        prompt = f"""
You are helping generate synthetic relational data.
Given this schema summary:
{schema_summary}

User instructions:
{instructions}

Return JSON only with this shape:
{{
  \"tables\": {{
    \"table_name\": {{
      \"column_name\": \"generation strategy guidance\"
    }}
  }}
}}
Keep guidance short and practical.
"""
        response = self.client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=temperature,
                response_mime_type='application/json',
            ) if types else None,
        )
        text = getattr(response, 'text', '') or '{}'
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {}

    def generate_sql_from_question(self, schema_description: str, question: str, temperature: float = 0.1) -> dict[str, Any]:
        if not self.is_available():
            return {
                'sql': '',
                'explanation': self.availability_reason(),
            }
        prompt = f"""
You translate natural language to PostgreSQL SQL.
Schema:
{schema_description}

Question: {question}

Return JSON only with keys: sql, explanation.
The SQL must be safe read-only SELECT.
"""
        response = self.client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=temperature,
                response_mime_type='application/json',
            ) if types else None,
        )
        text = getattr(response, 'text', '') or '{}'
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {'sql': '', 'explanation': text}

    def _validate_gemini_config(self) -> bool:
        if not genai:
            return False
        if self._looks_placeholder(settings.google_cloud_project):
            return False
        if settings.google_genai_use_vertexai:
            if self._looks_placeholder(self.credentials_path):
                return False
            if not Path(self.credentials_path).expanduser().exists():
                return False
        return True

    def _validate_langfuse_config(self) -> bool:
        if not Langfuse:
            return False
        return not (
            self._looks_placeholder(settings.langfuse_public_key)
            or self._looks_placeholder(settings.langfuse_secret_key)
        )

    def _looks_placeholder(self, value: str) -> bool:
        if not value:
            return True
        lowered = value.strip().lower()
        return lowered in PLACEHOLDER_FRAGMENTS or 'your-' in lowered
