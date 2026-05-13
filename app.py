from __future__ import annotations

import io
from pathlib import Path

import streamlit as st

from src.services.data_store import DataStore
from src.services.ddl_parser import DDLParser
from src.services.plotting_service import PlottingService
from src.services.query_service import QueryService
from src.services.synthetic_generator import SyntheticDataGenerator
from src.ui.components import app_header, info_card, sidebar_tabs

st.set_page_config(page_title='Grid University AI App', layout='wide')

parser = DDLParser()
generator = SyntheticDataGenerator()
store = DataStore()
query_service = QueryService()
plotting_service = PlottingService()
SAMPLE_DDL_DIR = Path(__file__).resolve().parent / 'ddl_samples'


def manifest_value(manifest, key: str, default=None):
    if manifest is None:
        return default
    if isinstance(manifest, dict):
        return manifest.get(key, default)
    return getattr(manifest, key, default)


if 'generated_tables' not in st.session_state:
    st.session_state.generated_tables = {}
if 'manifest' not in st.session_state:
    st.session_state.manifest = None
if 'table_edit_messages' not in st.session_state:
    st.session_state.table_edit_messages = {}
if 'table_fetch_results' not in st.session_state:
    st.session_state.table_fetch_results = {}

app_header()
tab = sidebar_tabs()

if tab == 'Data Generation':
    st.header('Synthetic Data Generation')

    sample_files = sorted([p.name for p in SAMPLE_DDL_DIR.glob('*.ddl')])
    sample_choice = st.selectbox('Or choose a sample DDL', options=['None'] + sample_files)
    uploaded_file = st.file_uploader('Upload DDL schema', type=['sql', 'ddl', 'txt'])
    instructions = st.text_area(
        'Generation instructions',
        placeholder='Example: generate realistic library data, mostly recent loan dates, members from US and Canada'
    )

    col1, col2 = st.columns(2)
    with col1:
        rows_per_table = st.number_input('Rows per table', min_value=1, max_value=5000, value=100, step=10)
    with col2:
        temperature = st.slider('Temperature', min_value=0.0, max_value=1.0, value=0.3, step=0.1)

    ddl_text = None
    source_name = None
    if uploaded_file is not None:
        ddl_text = uploaded_file.read().decode('utf-8')
        source_name = uploaded_file.name
    elif sample_choice != 'None':
        sample_path = SAMPLE_DDL_DIR / sample_choice
        ddl_text = sample_path.read_text(encoding='utf-8')
        source_name = sample_choice
        with st.expander('Preview selected sample DDL', expanded=False):
            st.code(ddl_text, language='sql')

    if ddl_text and st.button('Generate', type='primary'):
        schemas = parser.parse(ddl_text)
        st.session_state.generated_tables = generator.generate(
            schemas,
            rows_per_table=rows_per_table,
            instructions=instructions,
            temperature=temperature,
        )
        st.session_state.manifest = store.save_dataset(
            source_name or 'uploaded_schema.sql',
            instructions,
            rows_per_table,
            st.session_state.generated_tables,
        )
        st.session_state.table_edit_messages = {}
        st.session_state.table_fetch_results = {}
        dataset_id = manifest_value(st.session_state.manifest, 'dataset_id', 'unknown')
        st.success(
            f"Generated {len(st.session_state.generated_tables)} tables and saved dataset {dataset_id}."
        )

    if st.session_state.generated_tables:
        st.subheader('Generated table previews')
        st.caption(
            'Casual prompts now support both edits and fetch/show requests. Examples: '
            'fetch employee_id = 1 details, show salary where employee_id = 3, '
            'change salary where full_name = Darlene to 1000, '
            'change project_status of everybody to on hold, sort by employee_id descending, '
            'or sample 5 rows.'
        )

        for table_name in list(st.session_state.generated_tables.keys()):
            current_df = st.session_state.generated_tables[table_name]
            with st.expander(f'Table: {table_name}', expanded=False):
                st.dataframe(current_df.head(20), width='stretch')
                st.write(f'Rows: {len(current_df)} | Columns: {len(current_df.columns)}')

                existing_messages = st.session_state.table_edit_messages.get(table_name, [])
                for msg in existing_messages:
                    st.success(msg)

                fetch_result = st.session_state.table_fetch_results.get(table_name)
                if fetch_result is not None:
                    st.info('Last fetch/show result for this table')
                    st.dataframe(fetch_result, width='stretch')

                with st.form(key=f'edit_form_{table_name}'):
                    feedback = st.text_area(
                        f'Ask or modify {table_name} in natural language',
                        key=f'feedback_{table_name}',
                        placeholder='Example: fetch employee_id = 1 details, change salary where full_name = Darlene to 1000, set city to London for all rows',
                        height=100,
                    )
                    submitted = st.form_submit_button(f'Run prompt on {table_name}')

                if submitted:
                    result = generator.interpret_prompt(table_name, current_df, feedback)
                    st.session_state.table_edit_messages[table_name] = result['messages']
                    for msg in result['messages']:
                        st.success(msg)

                    if result['mode'] == 'fetch':
                        st.session_state.table_fetch_results[table_name] = result['dataframe']
                        st.dataframe(result['dataframe'], width='stretch')
                    else:
                        st.session_state.generated_tables[table_name] = result['dataframe']
                        st.session_state.table_fetch_results.pop(table_name, None)
                        if st.session_state.manifest:
                            dataset_id = manifest_value(st.session_state.manifest, 'dataset_id')
                            if dataset_id:
                                updated_manifest = store.update_dataset(
                                    dataset_id,
                                    st.session_state.generated_tables,
                                )
                                st.session_state.manifest = updated_manifest
                        st.dataframe(result['dataframe'].head(20), width='stretch')
                    st.rerun()

        manifest = st.session_state.manifest
        dataset_id = manifest_value(manifest, 'dataset_id')
        if manifest and dataset_id:
            zip_path = store.get_zip_path(dataset_id)
            with open(zip_path, 'rb') as f:
                st.download_button(
                    'Download ZIP archive',
                    data=f.read(),
                    file_name=zip_path.name,
                    mime='application/zip',
                )

            for table_name, df in st.session_state.generated_tables.items():
                csv_buffer = io.StringIO()
                df.to_csv(csv_buffer, index=False)
                st.download_button(
                    f'Download {table_name}.csv',
                    data=csv_buffer.getvalue(),
                    file_name=f'{table_name}.csv',
                    mime='text/csv',
                    key=f'download_{table_name}',
                )

    info_card(
        'Phase 1 status',
        'DDL parsing, more schema-aware synthetic data generation, preview, persistent natural-language edits, fetch/show prompts, and CSV/ZIP export are available.',
    )

else:
    st.header('Talk to your data')
    datasets = store.list_datasets()
    if not datasets:
        st.info('No datasets found yet. Generate one in the Data Generation tab first.')
    else:
        dataset_map = {f"{d['dataset_id']} - {d['source_name']}": d['dataset_id'] for d in datasets}
        selected = st.selectbox('Choose a stored dataset', options=list(dataset_map.keys()))
        dataset_id = dataset_map[selected]
        tables = store.load_dataset_tables(dataset_id)

        st.subheader('Available tables')
        for table_name, df in tables.items():
            st.write(f'**{table_name}**: {len(df)} rows × {len(df.columns)} columns')

        question = st.text_area(
            'Ask a question about your data',
            placeholder='Example: Show the top 10 members with the highest number of loans'
        )
        if st.button('Generate SQL answer'):
            answer = query_service.answer_question(tables, question)
            st.code(answer.sql or '-- No SQL could be generated --', language='sql')
            st.write(answer.explanation)
            if answer.rows:
                st.subheader('Query results')
                st.dataframe(answer.rows, width='stretch')
            else:
                st.info('No rows were returned for this question.')

        preview_table = st.selectbox('Preview a table for analysis', options=list(tables.keys()))
        preview_df = tables[preview_table]
        st.dataframe(preview_df.head(50), width='stretch')
        fig = plotting_service.auto_plot(preview_df)
        if fig is not None:
            st.plotly_chart(fig, width='stretch')

    info_card(
        'Phase 2/3 foundation',
        'This tab stores datasets for later analysis, uses Gemini to draft SQL from natural language, and auto-generates a simple plot from selected data.',
    )
