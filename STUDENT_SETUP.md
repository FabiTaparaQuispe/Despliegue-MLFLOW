# Configuración para estudiantes — Sesión 3

**Curso: Modelos en Producción | UNI 2026**
**Fecha: 07/06/2026**

---

## Prerrequisitos

- ✅ **Sesión 1 completada:** Docker Desktop corriendo, `uv` instalado, `GOOGLE_API_KEY` válida.
- ✅ **No se necesita Kubernetes** — esta sesión usa Docker Compose.
- 🔲 **GitHub (OPCIONAL):** solo si quieres correr el pipeline real de CI en tu fork.

---

## Paso 1 — Descarga y descomprime

1. Descarga `sesion_3_starter.zip` desde el Google Drive del curso.
2. Descomprime en una carpeta de tu elección.
3. Abre la terminal en esa carpeta.

---

## Paso 2 — Sincroniza dependencias

```bash
cd rag-api
uv sync
# Instala: fastapi, chromadb, genai, prometheus-fastapi-instrumentator,
#          pytest, ruff, mlflow, pre-commit, hypothesis (y más)
```

Verifica:
```bash
uv run python -c "import fastapi, chromadb, mlflow, prometheus_fastapi_instrumentator; print('OK')"
```

---

## Paso 3 — Instala pre-commit hooks (local quality gate)

```bash
# Desde dentro de rag-api/:
uv run pre-commit install
# Resultado: hooks instalados en .git/hooks/pre-commit
```

Verifica:
```bash
uv run pre-commit run --all-files
# Debe terminar en verde (o amarillo si corrigió algo automáticamente)
```

---

## Paso 4 — Calidad local (sin GitHub, sin key real)

```bash
# Lint:
uv run ruff check .

# Tests (Gemini y ChromaDB están mockeados — no requiere GOOGLE_API_KEY):
uv run pytest -q
# Esperado: todos los tests pasan (unit + contract + property + eval)
```

Si algún test falla, revisa el mensaje de error — son descriptivos y te dicen exactamente qué está mal.

---

## Paso 5 — Levanta el stack Docker Compose

```bash
# Desde la carpeta raíz (donde está rag-api/ y observability/)
export GOOGLE_API_KEY="AIza..."   # tu key de Sesión 1

docker compose -f rag-api/docker-compose.yml up -d
# Levanta: api (localhost:8000) + chroma (localhost:8001)
```

Verifica:
```bash
curl http://localhost:8000/
# Esperado: {"status":"ok","model":"gemini-3.1-flash-lite-preview",...}
```

---

## Paso 6 — Ingesta documentos (necesario antes de los queries)

Desde el notebook (`session3_cicd_mlflow_student.ipynb`) hay celdas para ingestar. También puedes hacerlo manualmente:

```bash
cd rag-api
curl -X POST http://localhost:8000/ingest \
  -F "file=@data/circulares_sbs/circular_B_2244_2024.md" \
  -F "source_id=circular_B_2244_2024" \
  -F "date=2024-03" \
  -F "doc_type=text"
```

Repite para `circular_B_2198_2022.md` y `circular_B_2251_2024.md`.

---

## Paso 7 — MLflow local (experimentos de evaluación RAG)

```bash
# Desde la carpeta raíz:
uv run python mlflow/evaluate_rag.py
# Corre 3 configuraciones del RAG y las loguea en sqlite

# Ver resultados:
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
# → Abre http://localhost:5000 en el navegador
```

---

## Paso 8 — Observabilidad (Prometheus + Grafana)

```bash
# Desde la carpeta raíz (base + overlay juntos):
docker compose \
  -f rag-api/docker-compose.yml \
  -f observability/docker-compose.observability.yml \
  up -d

# Grafana:    http://localhost:3000
# Prometheus: http://localhost:9090
```

Genera carga para ver los paneles moverse:
```bash
for i in $(seq 1 20); do
  curl -s -X POST http://localhost:8000/query/json \
    -H "Content-Type: application/json" \
    -d '{"question":"¿Qué es una operación sospechosa?"}' > /dev/null
  sleep 1
done
```

---

## Paso 9 — (OPCIONAL) CI real en tu fork

Solo si tienes cuenta de GitHub:

```bash
# 1. Fork del repo y clone:
gh repo fork rlopezvera/202605-UNI-mlops --clone

# 2. Configura el secreto (solo si quieres el AI reviewer BONUS):
gh secret set GOOGLE_API_KEY

# 3. Haz un cambio en session_3/rag-api/ y push:
git switch -c s3-mi-demo
# ... haz un cambio ...
git add modelos_en_produccion/session_3/rag-api
git commit -m "ci: mi primer pipeline S3"
git push -u origin s3-mi-demo

# 4. Mira el pipeline en GitHub Actions:
gh run watch
```

---

## Paso 10 — Abre el notebook

```bash
# Desde la carpeta raíz o dentro de session_3/:
uv run jupyter notebook session3_cicd_mlflow_student.ipynb
```

Ejecútalo de arriba hacia abajo. Las celdas de ejercicio tienen `# TU CÓDIGO AQUÍ`.

---

## Apagado limpio

```bash
# Apagar el stack (preserva el volumen de chroma):
docker compose \
  -f rag-api/docker-compose.yml \
  -f observability/docker-compose.observability.yml \
  down

# Apagar y borrar datos de chroma:
docker compose \
  -f rag-api/docker-compose.yml \
  -f observability/docker-compose.observability.yml \
  down -v

# Matar mlflow ui si está corriendo:
pkill -f "mlflow ui"
```

---

## Verificación final — "tienes todo si..."

- `uv run pytest -q` → verde (todos los tests pasan)
- `uv run pre-commit run --all-files` → verde
- `curl http://localhost:8000/` → `{"status":"ok",...}`
- `http://localhost:5000` → MLflow UI con al menos 3 runs
- `http://localhost:3000` → Grafana con el dashboard RAG cargado

---

## Problemas frecuentes

| Problema | Solución |
|---|---|
| `ImportError: prometheus_fastapi_instrumentator` | `uv sync` (debe estar en runtime deps) |
| Puerto 8000 ocupado | `docker compose down` y reintentar |
| `mlflow.db` no existe | Corre `evaluate_rag.py` primero |
| Grafana muestra "No data" | Verifica que lanzaste base + overlay JUNTOS con `-f ... -f ...` |
| `git commit` bloqueado por pre-commit | Lee el error — te dice exactamente qué corregir |
| Tests de eval fallan | Verifica que `mlflow/gold_questions.json` existe |
