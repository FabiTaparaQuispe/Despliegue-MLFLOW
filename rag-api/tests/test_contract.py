"""
tests/test_contract.py — Contract / schema tests (Sesión 3 · Bloque 4)

QUÉ SON LOS CONTRACT TESTS:
  Validan la *forma* (shape) de cada respuesta de la API usando modelos Pydantic.
  Si un campo cambia de nombre, desaparece, o cambia de tipo → el test falla.

POR QUÉ IMPORTAN PARA ML:
  Los sistemas RAG tienen muchos consumidores (frontends, dashboards, integraciones).
  Si el schema de RAGResponse cambia silenciosamente (ej: "sources" pasa a "fuentes"),
  todos los consumidores se rompen. Los contract tests son la red de seguridad más barata.

Todos los tests corren OFFLINE (mocks de conftest.py).
Correr: uv run pytest tests/test_contract.py -v
"""

from pydantic import BaseModel

# ── Modelos Pydantic que replican el contrato de la API ──────────────────────
# Definidos aquí (no importados de la app) para que el test sea independiente.
# Si la app cambia un campo y estos modelos no se actualizan, el test falla.


class HealthContract(BaseModel):
    """Contrato del GET / — health check."""

    status: str
    model: str
    text_docs: int
    # embed_model e image_docs son opcionales en el contrato (pueden agregarse sin romper)


class IngestContract(BaseModel):
    """Contrato del POST /ingest."""

    status: str
    chunks_indexed: int
    collection: str


class RAGResponseContract(BaseModel):
    """Contrato del POST /query/json."""

    answer: str
    sources: list[str]
    confidence_note: str


# ── Contract tests: GET / ────────────────────────────────────────────────────


def test_health_contract_valid(client):
    """El health check debe cumplir el contrato HealthContract."""
    resp = client.get("/")
    assert resp.status_code == 200
    # Pydantic strict: si falta un campo requerido o el tipo es incorrecto → ValidationError
    contract = HealthContract(**resp.json())
    assert contract.status == "ok"
    assert contract.text_docs >= 0


def test_health_status_is_string(client):
    body = client.get("/").json()
    assert isinstance(body["status"], str)


def test_health_model_is_string(client):
    body = client.get("/").json()
    assert isinstance(body["model"], str)
    assert len(body["model"]) > 0


def test_health_text_docs_non_negative(client):
    body = client.get("/").json()
    assert body["text_docs"] >= 0


# ── Contract tests: POST /ingest ─────────────────────────────────────────────

INGEST_PAYLOAD = {
    "text_content": (
        "# Circular Test\n\n" "## Artículo 1\n\nContenido del artículo uno para contract test.\n"
    ),
    "source_id": "contract_test_doc",
    "date": "2024-01",
    "doc_type": "text",
}


def test_ingest_contract_valid(client):
    """El ingest debe cumplir el contrato IngestContract."""
    resp = client.post("/ingest", data=INGEST_PAYLOAD)
    assert resp.status_code == 200
    contract = IngestContract(**resp.json())
    assert contract.status == "ok"
    assert contract.chunks_indexed >= 1
    assert contract.collection in ("circulares_sbs", "vouchers_financieros")


def test_ingest_chunks_indexed_is_int(client):
    resp = client.post("/ingest", data=INGEST_PAYLOAD)
    body = resp.json()
    assert isinstance(body["chunks_indexed"], int)


def test_ingest_collection_is_string(client):
    resp = client.post("/ingest", data=INGEST_PAYLOAD)
    body = resp.json()
    assert isinstance(body["collection"], str)
    assert len(body["collection"]) > 0


# ── Contract tests: POST /query/json ─────────────────────────────────────────


def test_query_contract_valid(populated_client):
    """La respuesta RAG debe cumplir el contrato RAGResponseContract."""
    resp = populated_client.post(
        "/query/json",
        json={"question": "¿Qué es una operación sospechosa?"},
    )
    assert resp.status_code == 200
    contract = RAGResponseContract(**resp.json())
    assert len(contract.answer) > 0
    assert isinstance(contract.sources, list)
    assert isinstance(contract.confidence_note, str)


def test_query_answer_non_empty_string(populated_client):
    body = populated_client.post(
        "/query/json",
        json={"question": "¿Cuáles son las obligaciones del oficial?"},
    ).json()
    assert isinstance(body.get("answer"), str)
    assert len(body["answer"]) > 0


def test_query_sources_is_list(populated_client):
    body = populated_client.post(
        "/query/json",
        json={"question": "¿Cuáles son las obligaciones del oficial?"},
    ).json()
    assert isinstance(body.get("sources"), list)


def test_query_confidence_note_exists(populated_client):
    body = populated_client.post(
        "/query/json",
        json={"question": "¿Cuáles son las obligaciones del oficial?"},
    ).json()
    assert "confidence_note" in body
    assert isinstance(body["confidence_note"], str)


# ── Contract tests: errores bien formados ────────────────────────────────────


def test_503_has_detail_field(client):
    """
    El contrato de error 503 debe incluir el campo 'detail'.
    Los clientes que consumen la API deben poder mostrar este mensaje al usuario.
    """
    # Hacemos una consulta a un client sin datos — puede ser 503 si la colección está vacía
    resp = client.post("/query/json", json={"question": "pregunta cualquiera"})
    if resp.status_code == 503:
        body = resp.json()
        assert "detail" in body, "Los errores 503 deben tener campo 'detail'"
        assert isinstance(body["detail"], str)
        assert len(body["detail"]) > 0


def test_ingest_bad_doc_type_returns_4xx(client):
    """Ingestar una imagen sin archivo debe retornar 400."""
    resp = client.post(
        "/ingest",
        data={
            "source_id": "test",
            "date": "2024-01",
            "doc_type": "image",
            # Sin archivo → debe fallar con 400
        },
    )
    assert resp.status_code in (400, 422)
