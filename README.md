# Grid University - Synthetic Data Generation & Talk to Your Data

A Streamlit-based conversational AI application for:
- **Phase 1:** generating valid synthetic relational data from uploaded SQL DDL
- **Phase 2/3 foundation:** querying stored data in natural language and visualizing results

## Stack
- **LLM:** Gemini via **Google GenAI SDK** on **Vertex AI**
- **UI:** Streamlit
- **DB:** PostgreSQL
- **Observability:** Langfuse
- **Packaging:** Docker / Docker Compose

## Features implemented
- Upload `.sql`, `.ddl`, or `.txt` DDL file
- Parse tables, columns, primary keys, foreign keys, nullability, and common SQL types
- Generate synthetic data with PK/FK consistency
- Optional Gemini-assisted generation instructions
- Preview each generated table in the UI
- Modify generated data via textual feedback
- Save outputs as CSV files and ZIP archive
- Register generated datasets for later use in **Talk to your data**
- Foundation for natural language SQL querying and plotting

## Project structure
```text
grid-university-ai-app/
├── app.py
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── .env.example
├── ddl_samples/
├── data/generated/
├── artifacts/
└── src/
    ├── config.py
    ├── models.py
    ├── services/
    │   ├── ddl_parser.py
    │   ├── synthetic_generator.py
    │   ├── llm_service.py
    │   ├── data_store.py
    │   ├── query_service.py
    │   └── plotting_service.py
    └── ui/
        └── components.py
```

## Setup
1. Copy env file:
   ```bash
   cp .env.example .env
   ```
2. Add your GCP service account credentials into `credentials/service-account.json`
3. Start the app:
   ```bash
   docker compose up --build
   ```
4. Open `http://localhost:8501`

## Notes on Gemini SDK
This scaffold uses the current **Google GenAI SDK** package `google-genai` and Vertex AI environment variables, aligned with current Google Cloud docs.

## Demo flow
1. Open **Data Generation**
2. Upload a DDL schema
3. Add generation instructions
4. Set number of rows and temperature
5. Click **Generate**
6. Preview tables, apply modifications, and export CSV/ZIP
7. Switch to **Talk to your data** to ask questions over stored datasets

## What to show your professor
- Running UI with uploaded DDL
- Generated tables preview
- User-driven table modification prompt
- Downloadable CSV/ZIP data package
- Source code structure and explainable pipeline
