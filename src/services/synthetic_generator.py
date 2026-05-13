from __future__ import annotations

import random
import re
from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd
from faker import Faker

from src.models import TableSchema
from src.services.llm_service import GeminiService


class SyntheticDataGenerator:
    def __init__(self) -> None:
        self.fake = Faker()
        self.llm = GeminiService()
        self.departments = [
            'Engineering', 'HR', 'Finance', 'Marketing', 'Sales', 'Operations', 'IT', 'Legal', 'Support', 'R&D'
        ]
        self.job_titles = [
            'Software Engineer', 'Senior Software Engineer', 'Data Analyst', 'Product Manager', 'HR Specialist',
            'Finance Manager', 'Sales Executive', 'Operations Analyst', 'QA Engineer', 'DevOps Engineer'
        ]
        self.assignment_roles = ['Developer', 'Tester', 'Lead', 'Analyst', 'Coordinator']
        self.employment_statuses = ['Active', 'On Leave', 'Probation', 'Contract']
        self.project_statuses = ['Planned', 'Active', 'On Hold', 'Completed', 'Cancelled']
        self.review_statuses = ['Completed', 'Scheduled', 'In Progress']
        self.performance_comments = [
            'Consistently meets expectations and collaborates well with the team.',
            'Shows strong ownership and delivers quality work on time.',
            'Needs improvement in communication and prioritization.',
            'Demonstrates leadership potential and supports team goals effectively.',
        ]
        self.goals_bank = [
            'Improve delivery speed', 'Mentor junior teammates', 'Reduce defect rate', 'Increase customer satisfaction',
            'Complete certification', 'Improve cross-team collaboration'
        ]
        self.library_genres = ['Fiction', 'Mystery', 'Fantasy', 'Science', 'History', 'Biography', 'Romance']
        self.restaurant_cuisines = ['Italian', 'Indian', 'Mexican', 'American', 'Japanese', 'Thai', 'French']
        self.menu_categories = ['Starter', 'Main Course', 'Dessert', 'Beverage', 'Special']
        self.benefit_names = ['Health Insurance', 'Dental Plan', 'Retirement Plan', 'Transport Allowance', 'Meal Card']

    def interpret_prompt(self, table_name: str, df: pd.DataFrame, prompt: str) -> dict[str, Any]:
        lowered = prompt.lower().strip()
        if self._is_fetch_intent(lowered):
            details_df, message = self.fetch_details(df, prompt)
            return {
                'mode': 'fetch',
                'dataframe': details_df,
                'messages': [message],
            }

        updated_df, actions = self.apply_feedback(table_name, df, prompt)
        return {
            'mode': 'edit',
            'dataframe': updated_df,
            'messages': actions,
        }

    def fetch_details(self, df: pd.DataFrame, prompt: str) -> tuple[pd.DataFrame, str]:
        selector = self._extract_fetch_selector(prompt, df)
        if selector is None:
            return df.head(10).copy(), 'I could not identify the filter clearly, so I am showing the first 10 rows.'

        col, raw_value = selector
        mask = self._build_column_match_mask(df, col, raw_value)
        result = df.loc[mask].copy()
        if result.empty:
            return result, f"No rows matched {col} = {raw_value}."
        return result, f"Fetched {len(result)} row(s) where {col} matches {raw_value}."

    def generate(self, schemas: list[TableSchema], rows_per_table: int, instructions: str = '', temperature: float = 0.3) -> dict[str, pd.DataFrame]:
        tables: dict[str, pd.DataFrame] = {}
        ordered = self._topological_sort(schemas)
        strategy_map = self._load_strategy_map(ordered, instructions, temperature)

        for schema in ordered:
            records = []
            for idx in range(rows_per_table):
                row = {}
                for column in schema.columns:
                    row[column.name] = self._generate_value(column, idx, schema.name, tables, strategy_map, row, rows_per_table)
                records.append(row)
            df = pd.DataFrame(records)
            df = self._post_process_table(schema.name, df, tables)
            df = self._enforce_nullable(df, schema)
            df = self._fix_unique_columns(df, schema)
            tables[schema.name] = df
        return tables

    def apply_feedback(self, table_name: str, df: pd.DataFrame, feedback: str) -> tuple[pd.DataFrame, list[str]]:
        lowered = feedback.lower().strip()
        new_df = df.copy()
        actions: list[str] = []

        if not lowered:
            return new_df, ['No changes applied: empty prompt.']

        matched_col = self._match_column_from_feedback(new_df, lowered)
        conditional_assignment = self._extract_conditional_assignment(feedback, new_df)
        assignment = None if conditional_assignment else self._extract_assignment(feedback, new_df)
        assignment_count = None

        if conditional_assignment:
            target_col, raw_value, selector_col, selector_value = conditional_assignment
            converted_value = self._coerce_value_for_column(raw_value, new_df[target_col])
            target_idx = new_df.index[self._build_column_match_mask(new_df, selector_col, selector_value)]
            if len(target_idx) > 0:
                new_df.loc[target_idx, target_col] = converted_value
                actions.append(
                    f"Set {target_col} to {converted_value} for {len(target_idx)} matching row(s) where {selector_col} matches {selector_value}."
                )
            else:
                actions.append(f"No rows matched {selector_col} = {selector_value}, so no values were changed.")

        elif assignment:
            target_col, raw_value, scope = assignment
            converted_value = self._coerce_value_for_column(raw_value, new_df[target_col])
            assignment_count = self._extract_count(lowered)
            if scope == 'all':
                new_df[target_col] = converted_value
                actions.append(f'Set every value in {target_col} to {converted_value}.')
            elif assignment_count is not None:
                target_idx = new_df.head(assignment_count).index
                new_df.loc[target_idx, target_col] = converted_value
                actions.append(f'Set {target_col} to {converted_value} for the first {len(target_idx)} rows.')
            else:
                actions.append(
                    f"I did not apply a global change to {target_col} because your prompt did not explicitly say all/every/everybody/all rows."
                )

        if self._wants_sort(lowered) and len(new_df.columns) > 0:
            sort_col = matched_col or new_df.columns[0]
            ascending = not self._wants_desc(lowered)
            new_df = new_df.sort_values(by=sort_col, ascending=ascending, na_position='last').reset_index(drop=True)
            actions.append(f'Sorted rows by {sort_col} ({"ascending" if ascending else "descending"}).')

        if self._wants_shuffle(lowered):
            new_df = new_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
            actions.append('Shuffled row order.')

        if self._wants_more_nulls(lowered):
            target_col = matched_col or self._first_nullable_candidate(new_df)
            if target_col:
                frac = self._extract_percent(lowered, default=0.2)
                sample_idx = new_df.sample(frac=min(max(frac, 0.01), 0.95), random_state=42).index
                new_df.loc[sample_idx, target_col] = None
                actions.append(f'Inserted null/blank values into {target_col} for about {int(frac * 100)}% of rows.')

        if self._wants_fewer_nulls(lowered):
            target_col = matched_col or self._first_text_column(new_df)
            if target_col:
                fill_value = self._default_fill_value(target_col, new_df[target_col])
                before = int(new_df[target_col].isna().sum())
                new_df[target_col] = new_df[target_col].fillna(fill_value)
                after = int(new_df[target_col].isna().sum())
                actions.append(f'Filled {before - after} missing values in {target_col}.')

        if self._wants_shift_dates(lowered):
            days = self._extract_days(lowered, default=30)
            direction = -1 if self._wants_past(lowered) else 1
            moved = []
            for col in new_df.columns:
                if 'date' in col.lower() or 'time' in col.lower():
                    parsed = pd.to_datetime(new_df[col], errors='coerce')
                    if parsed.notna().any():
                        parsed = parsed + pd.to_timedelta(direction * days, unit='D')
                        new_df[col] = parsed.dt.date.where(parsed.notna(), new_df[col])
                        moved.append(col)
            if moved:
                word = 'backward' if direction < 0 else 'forward'
                actions.append(f'Shifted date columns {word} by {days} days: {", ".join(moved)}.')

        if self._wants_upper(lowered):
            target_col = matched_col or self._first_text_column(new_df)
            if target_col:
                new_df[target_col] = new_df[target_col].astype(str).str.upper()
                actions.append(f'Converted {target_col} to uppercase.')

        if self._wants_lower(lowered):
            target_col = matched_col or self._first_text_column(new_df)
            if target_col:
                new_df[target_col] = new_df[target_col].astype(str).str.lower()
                actions.append(f'Converted {target_col} to lowercase.')

        if self._wants_title(lowered):
            target_col = matched_col or self._first_text_column(new_df)
            if target_col:
                new_df[target_col] = new_df[target_col].astype(str).str.title()
                actions.append(f'Converted {target_col} to title case.')

        if self._wants_remove_duplicates(lowered):
            before = len(new_df)
            new_df = new_df.drop_duplicates().reset_index(drop=True)
            actions.append(f'Removed {before - len(new_df)} duplicate rows.')

        sampled_rows = self._extract_row_sample(lowered)
        if sampled_rows is not None:
            old_len = len(new_df)
            sampled_rows = min(max(1, sampled_rows), len(new_df))
            new_df = new_df.sample(n=sampled_rows, random_state=42).reset_index(drop=True)
            actions.append(f'Sampled {len(new_df)} rows from {old_len}.')

        limit = None if assignment_count is not None else self._extract_row_limit(lowered)
        if limit is not None:
            old_len = len(new_df)
            new_df = new_df.head(limit).reset_index(drop=True)
            actions.append(f'Limited rows from {old_len} to {len(new_df)}.')

        if not actions:
            actions.append(
                'I could not understand that request yet. Examples: fetch employee_id = 1 details, '
                'change salary where full_name = Darlene to 1000, change project_status of everybody to on hold, '
                'sort by employee_id descending, or sample 5 rows.'
            )

        return new_df, actions

    def _generate_value(self, column, idx: int, table_name: str, tables: dict[str, pd.DataFrame], strategy_map: dict[str, Any], current_row: dict[str, Any], rows_per_table: int) -> Any:
        if column.references_table == table_name:
            return self._generate_self_referential_value(idx)
        if column.references_table and column.references_table in tables:
            return self._generate_foreign_key_value(column, idx, tables)

        dtype = column.data_type.lower()
        cname = column.name.lower()
        tname = table_name.lower()
        guidance = strategy_map.get('tables', {}).get(table_name, {}).get(column.name, '').lower()

        if column.primary_key or 'serial' in dtype:
            return idx + 1
        if cname == 'full_name':
            return self.fake.name()
        if cname == 'first_name':
            return self.fake.first_name()
        if cname == 'last_name':
            return self.fake.last_name()
        if cname == 'middle_name':
            return self.fake.first_name() if random.random() < 0.6 else None
        if cname == 'email':
            return self.fake.unique.email()
        if cname in {'phone_number', 'phone'}:
            return self.fake.phone_number()
        if cname in {'department_name', 'department'}:
            return self.departments[idx % len(self.departments)]
        if cname == 'job_title':
            return random.choice(self.job_titles)
        if cname == 'role':
            return random.choice(self.assignment_roles)
        if cname == 'employment_status':
            return random.choice(self.employment_statuses)
        if cname == 'project_status':
            return random.choice(self.project_statuses)
        if cname == 'review_status':
            return random.choice(self.review_statuses)
        if cname == 'project_name':
            return f"{random.choice(['Apollo', 'Nova', 'Atlas', 'Orion', 'Phoenix', 'Pulse'])} {idx + 1}"
        if cname == 'name' and 'company' in tname:
            return self.fake.company()
        if cname == 'name' and 'department' in tname:
            return self.departments[idx % len(self.departments)]
        if cname == 'benefit_name':
            return random.choice(self.benefit_names)
        if cname == 'industry':
            return random.choice(['Technology', 'Healthcare', 'Finance', 'Retail', 'Education', 'Manufacturing'])
        if cname == 'website':
            return self.fake.domain_name()
        if cname == 'city':
            return self.fake.city()
        if cname == 'state':
            return self.fake.state_abbr()
        if cname == 'zip_code':
            return self.fake.postcode()
        if cname == 'country':
            return self.fake.country()
        if cname in {'address', 'location'}:
            return self.fake.address().replace('\n', ', ')
        if cname == 'genre':
            return random.choice(self.library_genres)
        if cname == 'cuisine':
            return random.choice(self.restaurant_cuisines)
        if cname == 'category':
            return random.choice(self.menu_categories)
        if cname == 'restaurant_name':
            return f"{self.fake.last_name()} {random.choice(['Bistro', 'Kitchen', 'Grill', 'Cafe', 'House'])}"
        if cname == 'item_name':
            return f"{random.choice(['Classic', 'Spicy', 'House', 'Signature'])} {random.choice(['Pasta', 'Burger', 'Salad', 'Soup', 'Taco'])}"
        if cname == 'special_request':
            return random.choice(['Window seat', 'Birthday setup', 'No peanuts', 'High chair', None])
        if cname == 'comments':
            return random.choice(self.performance_comments)
        if cname == 'goals_set':
            return random.choice(self.goals_bank)
        if cname == 'description':
            return self.fake.sentence(nb_words=12)

        if cname in {'membership_date', 'hire_date', 'assigned_date'}:
            return self.fake.date_between(start_date='-5y', end_date='today')
        if cname == 'loan_date':
            return self.fake.date_between(start_date='-2y', end_date='today')
        if cname == 'due_date':
            base = current_row.get('loan_date', self.fake.date_between(start_date='-2y', end_date='today'))
            return base + timedelta(days=random.randint(7, 30))
        if cname == 'return_date':
            loan_date = current_row.get('loan_date')
            if loan_date and random.random() < 0.75:
                return loan_date + timedelta(days=random.randint(1, 40))
            return None
        if cname == 'reservation_date':
            return self.fake.date_between(start_date='today', end_date='+90d')
        if cname in {'opening_date', 'published_date', 'birth_date', 'start_date'}:
            return self.fake.date_between(start_date='-10y', end_date='today')
        if cname == 'end_date':
            start = current_row.get('start_date')
            if start and random.random() < 0.8:
                return start + timedelta(days=random.randint(30, 720))
            return None
        if 'timestamp' in dtype:
            return datetime.now() - timedelta(days=random.randint(0, 3650))
        if 'date' in dtype:
            return self.fake.date_between(start_date='-5y', end_date='today')

        if cname == 'salary':
            return round(random.uniform(45000, 180000), 2)
        if cname == 'budget':
            return round(random.uniform(50000, 2000000), 2)
        if cname == 'allocation_pct':
            return round(random.uniform(10, 100), 2)
        if cname == 'hours_worked':
            return round(random.uniform(20, 220), 2)
        if cname == 'rating':
            return round(random.uniform(1, 5), 1)
        if cname == 'price':
            return round(random.uniform(5, 80), 2)
        if cname == 'party_size':
            return random.randint(1, 12)
        if 'int' in dtype:
            return random.randint(1, rows_per_table)
        if 'numeric' in dtype or 'decimal' in dtype or 'real' in dtype or 'double' in dtype:
            return round(random.uniform(1, 1000), 2)
        if 'bool' in dtype:
            return random.choice([True, False])
        if 'isbn' in cname:
            return self.fake.isbn13(separator='-')
        if 'title' in cname:
            return ' '.join(self.fake.words(nb=3)).title()
        if 'name' in cname and 'company' in guidance:
            return self.fake.company()
        if 'name' in cname:
            return self.fake.name()
        if 'text' in dtype:
            return self.fake.sentence(nb_words=12)
        return self.fake.word()

    def _generate_foreign_key_value(self, column, idx: int, tables: dict[str, pd.DataFrame]) -> Any:
        ref_df = tables[column.references_table]
        ref_col = column.references_column or ref_df.columns[0]
        return ref_df.iloc[idx % len(ref_df)][ref_col]

    def _generate_self_referential_value(self, idx: int) -> Any:
        if idx == 0 or random.random() < 0.35:
            return None
        return random.randint(1, idx)

    def _post_process_table(self, table_name: str, df: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
        tname = table_name.lower()
        if tname == 'projects' and {'start_date', 'end_date'}.issubset(df.columns):
            starts = pd.to_datetime(df['start_date'], errors='coerce')
            ends = pd.to_datetime(df['end_date'], errors='coerce')
            invalid = ends.notna() & starts.notna() & (ends < starts)
            df.loc[invalid, 'end_date'] = (starts[invalid] + pd.to_timedelta(90, unit='D')).dt.date
        if tname == 'loans' and {'loan_date', 'due_date'}.issubset(df.columns):
            loans = pd.to_datetime(df['loan_date'], errors='coerce')
            df['due_date'] = (loans + pd.to_timedelta(14, unit='D')).dt.date
            if 'return_date' in df.columns:
                returns = pd.to_datetime(df['return_date'], errors='coerce')
                invalid = returns.notna() & loans.notna() & (returns < loans)
                df.loc[invalid, 'return_date'] = (loans[invalid] + pd.to_timedelta(7, unit='D')).dt.date
        if tname == 'reservations' and 'party_size' in df.columns:
            df['party_size'] = df['party_size'].clip(lower=1, upper=12)
        if tname == 'restaurants' and 'rating' in df.columns:
            df['rating'] = df['rating'].clip(lower=1.0, upper=5.0)
        return df

    def _enforce_nullable(self, df: pd.DataFrame, schema: TableSchema) -> pd.DataFrame:
        for column in schema.columns:
            if column.nullable and not column.primary_key and column.name in df.columns:
                if column.references_table:
                    null_prob = 0.15
                elif column.name.lower() in {'middle_name', 'return_date', 'special_request', 'manager_id', 'end_date'}:
                    null_prob = 0.35
                else:
                    null_prob = 0.08
                mask = [random.random() < null_prob for _ in range(len(df))]
                df.loc[mask, column.name] = None
        return df

    def _fix_unique_columns(self, df: pd.DataFrame, schema: TableSchema) -> pd.DataFrame:
        for column in schema.columns:
            if column.unique and column.name in df.columns:
                df[column.name] = self._deduplicate(df[column.name])
        return df

    def _deduplicate(self, series: pd.Series) -> pd.Series:
        seen = {}
        values = []
        for value in series:
            if pd.isna(value):
                values.append(value)
                continue
            base = str(value)
            count = seen.get(base, 0)
            seen[base] = count + 1
            values.append(base if count == 0 else f'{base}_{count}')
        return pd.Series(values)

    def _load_strategy_map(self, schemas: list[TableSchema], instructions: str, temperature: float) -> dict[str, Any]:
        if not instructions.strip() or not self.llm.is_available():
            return {}
        schema_summary = '\n'.join([f"Table {table.name}: " + ', '.join([f"{c.name} {c.data_type}" for c in table.columns]) for table in schemas])
        return self.llm.suggest_column_strategies(schema_summary, instructions, temperature)

    def _topological_sort(self, schemas: list[TableSchema]) -> list[TableSchema]:
        name_to_schema = {schema.name: schema for schema in schemas}
        visiting, visited, ordered = set(), set(), []

        def visit(schema: TableSchema):
            if schema.name in visited:
                return
            if schema.name in visiting:
                if schema.name not in visited:
                    ordered.append(schema)
                    visited.add(schema.name)
                return
            visiting.add(schema.name)
            for fk in schema.foreign_keys:
                ref = fk['references_table']
                if ref in name_to_schema and ref != schema.name:
                    visit(name_to_schema[ref])
            visiting.remove(schema.name)
            if schema.name not in visited:
                ordered.append(schema)
                visited.add(schema.name)

        for schema in schemas:
            visit(schema)
        return ordered

    def _is_fetch_intent(self, text: str) -> bool:
        return any(word in text.lower() for word in ['fetch', 'show', 'get', 'display', 'details', 'detail'])

    def _extract_fetch_selector(self, prompt: str, df: pd.DataFrame) -> tuple[str, str] | None:
        normalized = re.sub(r'\s+', ' ', prompt.strip())
        patterns = [
            r'([a-zA-Z0-9_]+)\s*=\s*([^\s]+)',
            r'where\s+([a-zA-Z0-9_]+)\s*=\s*([^\s]+)',
            r'([a-zA-Z0-9_]+)\s+is\s+([^\s]+)',
        ]
        for pattern in patterns:
            match = re.search(pattern, normalized, flags=re.IGNORECASE)
            if match:
                col = self._match_column_phrase(df, match.group(1), allow_partial=False)
                if col:
                    return col, match.group(2).strip().strip('"\'')
        return None

    def _match_column_from_feedback(self, df: pd.DataFrame, feedback: str) -> str | None:
        normalized_feedback = re.sub(r'[^a-z0-9_ ]', ' ', feedback.lower())
        candidates = [col for col in df.columns if col.lower() in normalized_feedback or col.lower().replace('_', ' ') in normalized_feedback]
        return max(candidates, key=len) if candidates else None

    def _extract_assignment(self, feedback: str, df: pd.DataFrame) -> tuple[str, str, str] | None:
        normalized = re.sub(r'\s+', ' ', feedback.strip())
        patterns = [
            r'(?:change|set|make|update|turn)\s+([a-zA-Z0-9_ ]+?)\s+(?:of\s+everybody|for\s+everybody|for\s+everyone|for\s+all|of\s+all|for\s+all rows|for\s+every row)?\s*to\s+(.+)$',
            r'(?:change|set|make|update|turn)\s+every(?:thing)?\s+in\s+([a-zA-Z0-9_ ]+?)\s+to\s+(.+)$',
            r'(?:put|keep)\s+([a-zA-Z0-9_ ]+?)\s+(?:as|to)\s+(.+)$',
        ]
        for pattern in patterns:
            match = re.search(pattern, normalized, flags=re.IGNORECASE)
            if match:
                col_phrase = match.group(1).strip()
                value_phrase = match.group(2).strip().strip('"\'')
                value_phrase = re.sub(r'\s+(for all rows|for every row|for everyone|for everybody|for all|of everybody|of everyone|of all)$', '', value_phrase, flags=re.IGNORECASE).strip()
                col = self._match_column_phrase(df, col_phrase, allow_partial=False)
                if col:
                    scope = 'all' if any(w in normalized.lower() for w in ['everybody', 'everyone', 'all', 'every row', 'all rows']) else 'partial'
                    return col, value_phrase, scope
        return None

    def _extract_conditional_assignment(self, feedback: str, df: pd.DataFrame) -> tuple[str, str, str, str] | None:
        normalized = re.sub(r'\s+', ' ', feedback.strip())
        lowered = normalized.lower()

        explicit_where = re.search(r'(?:change|set|make|update|turn)\s+([a-zA-Z0-9_ ]+)\s+where\s+([a-zA-Z0-9_ ]+)\s*=\s*(.+?)\s+to\s+(.+)$', normalized, flags=re.IGNORECASE)
        if explicit_where:
            target_col = self._match_column_phrase(df, explicit_where.group(1).strip(), allow_partial=False)
            selector_col = self._match_column_phrase(df, explicit_where.group(2).strip(), allow_partial=False)
            selector_value = explicit_where.group(3).strip().strip('"\'')
            new_value = explicit_where.group(4).strip().strip('"\'')
            if target_col and selector_col:
                return target_col, new_value, selector_col, selector_value

        for col in sorted(df.columns, key=len, reverse=True):
            col_pattern = col.lower().replace('_', ' ')
            patterns = [
                rf'^(?:change|set|make|update|turn)\s+(.+?)\s+{re.escape(col.lower())}\s+to\s+(.+)$',
                rf'^(?:change|set|make|update|turn)\s+(.+?)\s+{re.escape(col_pattern)}\s+to\s+(.+)$',
            ]
            for pattern in patterns:
                match = re.search(pattern, lowered)
                if match:
                    row_selector = self._normalize_selector(match.group(1).strip().strip('"\''))
                    value_phrase = match.group(2).strip().strip('"\'')
                    if any(token in row_selector for token in ['everybody', 'everyone', 'all rows', 'every row', 'for all', 'of all']):
                        continue
                    selector_col = self._best_selector_column(df, row_selector)
                    if selector_col and row_selector:
                        return col, value_phrase, selector_col, row_selector
        return None

    def _best_selector_column(self, df: pd.DataFrame, selector_value: str) -> str | None:
        object_cols = [col for col in df.columns if df[col].dtype == object]
        best_col = None
        best_matches = -1
        normalized_selector = self._normalize_selector(selector_value)
        for col in object_cols:
            normalized_series = df[col].fillna('').astype(str).str.lower().map(self._normalize_selector)
            match_count = int(normalized_series.str.contains(re.escape(normalized_selector), regex=True).sum())
            if match_count > best_matches:
                best_matches = match_count
                best_col = col
        return best_col if best_matches > 0 else None

    def _build_column_match_mask(self, df: pd.DataFrame, col: str, raw_value: str) -> pd.Series:
        series = df[col]
        coerced = self._coerce_value_for_column(raw_value, series)
        if coerced is None:
            return series.isna()
        if pd.api.types.is_numeric_dtype(series):
            numeric_series = pd.to_numeric(series, errors='coerce')
            return numeric_series == float(coerced)
        normalized_value = self._normalize_selector(str(coerced))
        normalized_series = series.fillna('').astype(str).str.lower().map(self._normalize_selector)
        return normalized_series.str.contains(re.escape(normalized_value), regex=True)

    def _normalize_selector(self, text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"['’]s\b", '', text)
        text = re.sub(r'[^a-z0-9@._\- ]+', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def _match_column_phrase(self, df: pd.DataFrame, phrase: str, allow_partial: bool = True) -> str | None:
        raw = phrase.lower().strip()
        normalized_phrase = raw.replace(' ', '_')
        for col in df.columns:
            normalized_col = col.lower()
            if normalized_col == normalized_phrase or normalized_col.replace('_', ' ') == raw:
                return col
        if allow_partial:
            for col in df.columns:
                normalized_col = col.lower()
                if normalized_col in normalized_phrase or normalized_phrase in normalized_col:
                    return col
        return None

    def _coerce_value_for_column(self, raw_value: str, series: pd.Series) -> Any:
        value = str(raw_value).strip().strip('"\'')
        if value.lower() in {'null', 'none', 'blank', 'empty'}:
            return None
        if pd.api.types.is_integer_dtype(series):
            digits = re.sub(r'[^0-9\-]', '', value)
            return int(digits) if digits else 0
        if pd.api.types.is_float_dtype(series) or pd.api.types.is_numeric_dtype(series):
            digits = re.sub(r'[^0-9.\-]', '', value)
            return float(digits) if digits else 0.0
        if pd.api.types.is_bool_dtype(series):
            return value.lower() in {'true', '1', 'yes', 'active'}
        return value

    def _extract_count(self, text: str) -> int | None:
        match = re.search(r'(?:first|top|only)\s+(\d+)\s+rows?', text, flags=re.IGNORECASE)
        return int(match.group(1)) if match else None

    def _first_text_column(self, df: pd.DataFrame) -> str | None:
        for col in df.columns:
            if df[col].dtype == object:
                return col
        return df.columns[0] if len(df.columns) else None

    def _first_nullable_candidate(self, df: pd.DataFrame) -> str | None:
        for col in df.columns:
            if df[col].dtype == object:
                return col
        return df.columns[0] if len(df.columns) else None

    def _extract_percent(self, feedback: str, default: float = 0.2) -> float:
        match = re.search(r'(\d{1,2})\s*%', feedback)
        if match:
            return int(match.group(1)) / 100.0
        match = re.search(r'(\d{1,2})\s*percent', feedback, flags=re.IGNORECASE)
        if match:
            return int(match.group(1)) / 100.0
        return default

    def _extract_days(self, feedback: str, default: int = 30) -> int:
        match = re.search(r'(\d+)\s*day', feedback, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
        match = re.search(r'(\d+)\s*month', feedback, flags=re.IGNORECASE)
        if match:
            return int(match.group(1)) * 30
        match = re.search(r'(\d+)\s*year', feedback, flags=re.IGNORECASE)
        if match:
            return int(match.group(1)) * 365
        return default

    def _extract_row_limit(self, feedback: str) -> int | None:
        patterns = [
            r'keep only\s+(\d+)\s+rows?',
            r'limit\s+(?:to\s+)?(\d+)\s+rows?',
            r'first\s+(\d+)\s+rows?',
            r'reduce\s+(?:to\s+)?(\d+)\s+rows?',
            r'only\s+(\d+)\s+rows?',
            r'make it\s+(\d+)\s+rows?',
        ]
        for pattern in patterns:
            match = re.search(pattern, feedback, flags=re.IGNORECASE)
            if match:
                return max(1, int(match.group(1)))
        return None

    def _extract_row_sample(self, feedback: str) -> int | None:
        patterns = [r'sample\s+(\d+)\s+rows?', r'random\s+(\d+)\s+rows?', r'pick\s+(\d+)\s+rows?']
        for pattern in patterns:
            match = re.search(pattern, feedback, flags=re.IGNORECASE)
            if match:
                return max(1, int(match.group(1)))
        return None

    def _default_fill_value(self, column_name: str, series: pd.Series) -> Any:
        lname = column_name.lower()
        if 'email' in lname:
            return self.fake.unique.email()
        if 'name' in lname:
            return self.fake.name()
        if 'city' in lname:
            return self.fake.city()
        if 'country' in lname:
            return self.fake.country()
        if 'date' in lname:
            return date.today()
        if pd.api.types.is_numeric_dtype(series):
            return 0
        return 'filled_value'

    def _wants_sort(self, text: str) -> bool:
        return any(word in text.lower() for word in ['sort', 'order', 'arrange'])

    def _wants_desc(self, text: str) -> bool:
        return any(word in text.lower() for word in ['desc', 'descending', 'highest first', 'largest first'])

    def _wants_shuffle(self, text: str) -> bool:
        return any(word in text.lower() for word in ['shuffle', 'randomize order', 'mix rows'])

    def _wants_more_nulls(self, text: str) -> bool:
        lower = text.lower()
        return any(phrase in lower for phrase in ['more null', 'add null', 'missing', 'blank values', 'empty values', 'more empty', 'more missing'])

    def _wants_fewer_nulls(self, text: str) -> bool:
        lower = text.lower()
        return any(phrase in lower for phrase in ['fill null', 'fill missing', 'remove null', 'fewer missing', 'complete missing', 'replace missing'])

    def _wants_shift_dates(self, text: str) -> bool:
        lower = text.lower()
        return any(phrase in lower for phrase in ['future date', 'move date', 'recent date', 'older date', 'newer date', 'later date', 'earlier date', 'shift date', 'dates'])

    def _wants_past(self, text: str) -> bool:
        lower = text.lower()
        return any(phrase in lower for phrase in ['past', 'earlier', 'older', 'back', 'previous'])

    def _wants_upper(self, text: str) -> bool:
        lower = text.lower()
        return any(phrase in lower for phrase in ['uppercase', 'upper case', 'capital letters', 'all caps'])

    def _wants_lower(self, text: str) -> bool:
        lower = text.lower()
        return any(phrase in lower for phrase in ['lowercase', 'lower case'])

    def _wants_title(self, text: str) -> bool:
        lower = text.lower()
        return any(phrase in lower for phrase in ['title case', 'proper case', 'capitalize'])

    def _wants_remove_duplicates(self, text: str) -> bool:
        lower = text.lower()
        return 'duplicate' in lower and any(word in lower for word in ['remove', 'drop', 'delete'])
