from __future__ import annotations

import json
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Dict

import pandas as pd

from src.config import DATA_DIR
from src.models import DatasetManifest


class DataStore:
    def save_dataset(self, source_name: str, instructions: str, rows_per_table: int, tables: Dict[str, pd.DataFrame]) -> DatasetManifest:
        dataset_id = datetime.now().strftime('%Y%m%d_%H%M%S')
        dataset_dir = DATA_DIR / dataset_id
        dataset_dir.mkdir(parents=True, exist_ok=True)

        files: dict[str, str] = {}
        for table_name, df in tables.items():
            file_path = dataset_dir / f'{table_name}.csv'
            df.to_csv(file_path, index=False)
            files[table_name] = str(file_path.relative_to(DATA_DIR.parent.parent)) if DATA_DIR.parent.parent in file_path.parents else str(file_path)

        self._write_zip(dataset_dir, tables)

        manifest = DatasetManifest(
            dataset_id=dataset_id,
            created_at=datetime.now().isoformat(),
            source_name=source_name,
            instructions=instructions,
            rows_per_table=rows_per_table,
            tables=list(tables.keys()),
            files=files,
        )
        self._write_manifest(dataset_dir, manifest)
        return manifest

    def list_datasets(self) -> list[dict]:
        datasets = []
        if not DATA_DIR.exists():
            return datasets
        for dataset_dir in sorted(DATA_DIR.iterdir(), reverse=True):
            manifest_path = dataset_dir / 'manifest.json'
            if manifest_path.exists():
                datasets.append(json.loads(manifest_path.read_text(encoding='utf-8')))
        return datasets

    def load_dataset_tables(self, dataset_id: str) -> dict[str, pd.DataFrame]:
        dataset_dir = DATA_DIR / dataset_id
        tables = {}
        for csv_file in dataset_dir.glob('*.csv'):
            tables[csv_file.stem] = pd.read_csv(csv_file)
        return tables

    def update_dataset(self, dataset_id: str, tables: Dict[str, pd.DataFrame]) -> dict:
        dataset_dir = DATA_DIR / dataset_id
        manifest_path = dataset_dir / 'manifest.json'
        if not manifest_path.exists():
            raise FileNotFoundError(f'Manifest not found for {dataset_id}')

        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        for table_name, df in tables.items():
            file_path = dataset_dir / f'{table_name}.csv'
            df.to_csv(file_path, index=False)
            manifest.setdefault('files', {})[table_name] = str(file_path)
            if table_name not in manifest.setdefault('tables', []):
                manifest['tables'].append(table_name)

        self._write_zip(dataset_dir, self.load_dataset_tables(dataset_id))
        manifest['updated_at'] = datetime.now().isoformat()
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        return manifest

    def get_zip_path(self, dataset_id: str) -> Path:
        dataset_dir = DATA_DIR / dataset_id
        for zip_file in dataset_dir.glob('*.zip'):
            return zip_file
        raise FileNotFoundError(f'No zip archive found for {dataset_id}')

    def _write_zip(self, dataset_dir: Path, tables: Dict[str, pd.DataFrame]) -> None:
        zip_path = dataset_dir / f'{dataset_dir.name}_dataset.zip'
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
            for table_name in tables:
                zf.write(dataset_dir / f'{table_name}.csv', arcname=f'{table_name}.csv')

    def _write_manifest(self, dataset_dir: Path, manifest: DatasetManifest) -> None:
        manifest_path = dataset_dir / 'manifest.json'
        manifest_path.write_text(json.dumps(manifest.model_dump(), indent=2), encoding='utf-8')
