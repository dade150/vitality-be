# diaLog2 (vitality-be)

Back-end in Python e FastAPI del prototipo **diaLog2**, sviluppato per la tesi di laurea magistrale in Ingegneria Informatica e dell'Automazione. L'applicazione mobile collegata si trova in [vitality-mobile](https://github.com/dade150/vitality-mobile).

Il servizio gestisce le parti che richiedono logica lato server o interazione con modelli linguistici (chat, ricerca documentale, analisi referti, stima nutrizionale, esportazione PDF e gestione diritti GDPR), mentre le operazioni CRUD ordinarie dell'app passano direttamente da Supabase con Row-Level Security.

*Nota: si tratta di un prototipo accademico, non di un dispositivo medico.*

## Funzionalità principali

- **Chat in streaming SSE** (`/api/chat/stream`) con pipeline asincrona scritta direttamente sull'SDK `google-genai` (senza framework esterni come LangChain).
- **Dual Hybrid RAG** su PostgreSQL/Supabase: combina ricerca vettoriale (`pgvector`, indice HNSW) e Full-Text Search (indice GIN) tramite Reciprocal Rank Fusion sui documenti clinici di riferimento e sui referti dell'utente, integrati con il contesto recente del diario.
- **Guardrail su tre livelli** (`services/guardrails/`): filtro deterministico in ingresso (valori glicemici critici, sintomi acuti, tentativi di prompt injection), classificatore semantico asincrono con output strutturato (`Pydantic v2`) e controllo in uscita sullo streaming.
- **Estrazione dati strutturati** con conferma esplicita lato utente prima del salvataggio su database.
- **Referti clinici e report PDF** (`PyMuPDF`): validazione e pulizia in RAM degli allegati caricati, generazione deterministica del riepilogo PDF per il medico e stima nutrizionale assistita su tabella CREA.
- **Sicurezza e privacy:** autenticazione JWT (Supabase Auth) propagata alle query RLS, verifica consenso AI, pseudonimizzazione dei dati anagrafici in RAM prima dell'invio agli endpoint UE di Vertex AI, rate limiting ed endpoint per export e cancellazione account (GDPR Art. 17 e 20).

## Stack

- Python 3.12, FastAPI, Uvicorn, Pydantic v2, Loguru, `uv`
- Supabase / PostgreSQL (`pgvector`, Full-Text Search, RLS)
- Google Cloud Vertex AI (`google-genai`: Gemini Flash e Gemini Embedding)
- PyMuPDF (`fitz`), pytest / pytest-asyncio

## Struttura del repository

```text
src/vitality_be/
  api/routes/          Endpoint REST (health, me, chat, nutrition, reports)
  core/                Configurazione, sicurezza JWT, consensi, middleware, rate limit
  db/                  Client Supabase per richiesta con propagazione JWT
  llm/                 Astrazione provider, client Vertex AI, embedder, prompt di sistema
  schemas/             Contratti Pydantic per chat, estrazione, nutrizione e referti
  services/            Orchestrazione chat, retriever RAG, estrattore, referti, report PDF
  services/guardrails/ Regole deterministiche, classificatore semantico, controllo output
scripts/               Script offline di preparazione, chunking e indicizzazione del corpus
sql/                   Migrazioni e hardening policy/RPC PostgreSQL
tests/                 Suite di test automatici pytest (unit, integrazione, sicurezza)
utility_tesi/          Appunti tecnici di progetto su RAG, referti e guardrail
```

## Avvio in locale

Prerequisiti: Python 3.12 e [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env
```

Compilare `.env` con le credenziali Supabase e Google Cloud (in locale è supportato anche `LLM_PROVIDER=echo` per avviare il server senza chiamate esterne).

```bash
uv run uvicorn vitality_be.main:app --reload --port 8000
```

Verifica stato: `GET http://localhost:8000/api/health`.

## Test

```bash
uv run pytest
```
