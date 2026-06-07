"""
tests/test_properties.py — Property-based tests con Hypothesis (Sesión 3 · Bloque 4)

QUÉ SON LOS PROPERTY-BASED TESTS:
  En lugar de escribir casos de prueba específicos (ej: "pregunta = '¿Qué es SPLAFT?'"),
  defines INVARIANTES que deben cumplirse para CUALQUIER entrada válida.
  Hypothesis genera cientos de inputs aleatorios y, si encuentra uno que viola
  la invariante, lo SHRINKS al caso mínimo que reproduce el fallo.

POR QUÉ IMPORTAN PARA ML:
  Los sistemas LLM tienen un espacio de entrada enorme. No puedes enumerar todos los
  casos manualmente. Hypothesis explora rincones que no pensarías testear:
  preguntas de un solo carácter, preguntas con emojis, preguntas en otros idiomas,
  preguntas extremadamente largas, etc.

  "Hypothesis encontró un crash con input de longitud cero que nadie había testeado"
  — un caso real en producción.

Invariantes que verificamos:
  1. La API nunca retorna 500 para inputs de forma válida (robustez).
  2. Si retorna 200, el body tiene siempre "answer" como string no vacío.
  3. Si retorna 200, "sources" es siempre una lista.
  4. "chunks_indexed" es siempre ≥ 0 después de un ingest.

Correr: uv run pytest tests/test_properties.py -v
"""

from hypothesis import given, settings
from hypothesis import strategies as st

# ── Invariante 1 & 2 & 3: query/json para inputs aleatorios ─────────────────


@settings(max_examples=30, deadline=10_000)
@given(question=st.text(min_size=1, max_size=500))
def test_query_never_returns_500(populated_client, question):
    """
    INVARIANTE: La API NUNCA devuelve 500 para una pregunta con shape válida.
    Los únicos códigos aceptables son 200 (success) y 503 (colección vacía).
    Un 500 indica un crash no manejado en el código de la app.
    """
    resp = populated_client.post(
        "/query/json",
        json={"question": question},
    )
    assert resp.status_code in (200, 503), (
        f"La API retornó {resp.status_code} para la pregunta: {question!r}\n"
        f"Body: {resp.text[:200]}"
    )


@settings(max_examples=30, deadline=10_000)
@given(question=st.text(min_size=1, max_size=300))
def test_query_200_answer_is_non_empty_string(populated_client, question):
    """
    INVARIANTE: Si la API retorna 200, el campo 'answer' es siempre
    un string no vacío. Nunca None, nunca "".
    """
    resp = populated_client.post(
        "/query/json",
        json={"question": question},
    )
    if resp.status_code == 200:
        body = resp.json()
        assert "answer" in body, f"Falta campo 'answer' para pregunta: {question!r}"
        assert isinstance(body["answer"], str), f"'answer' no es string para pregunta: {question!r}"
        assert len(body["answer"]) > 0, f"'answer' está vacío para pregunta: {question!r}"


@settings(max_examples=30, deadline=10_000)
@given(question=st.text(min_size=1, max_size=300))
def test_query_200_sources_is_list(populated_client, question):
    """
    INVARIANTE: Si la API retorna 200, el campo 'sources' es siempre
    una lista (puede estar vacía, pero debe ser lista).
    """
    resp = populated_client.post(
        "/query/json",
        json={"question": question},
    )
    if resp.status_code == 200:
        body = resp.json()
        assert isinstance(
            body.get("sources"), list
        ), f"'sources' no es lista para pregunta: {question!r}"


# ── Invariante 4: ingest para inputs aleatorios ──────────────────────────────


@settings(max_examples=20, deadline=10_000)
@given(
    content=st.text(min_size=10, max_size=2000),
    source_id=st.from_regex(r"[a-z][a-z0-9_]{0,49}", fullmatch=True),
)
def test_ingest_chunks_indexed_non_negative(client, content, source_id):
    """
    INVARIANTE: Después de ingestar texto (cualquier texto válido),
    chunks_indexed es siempre ≥ 0. Nunca negativo.
    Si el texto no tiene artículos, se indexa como un solo chunk (chunks_indexed = 1).
    """
    resp = client.post(
        "/ingest",
        data={
            "text_content": content,
            "source_id": source_id,
            "date": "2024-01",
            "doc_type": "text",
        },
    )
    # Puede retornar 200 (éxito) o 400 (contenido inválido como texto vacío)
    if resp.status_code == 200:
        body = resp.json()
        assert (
            body["chunks_indexed"] >= 0
        ), f"chunks_indexed negativo ({body['chunks_indexed']}) para source_id={source_id!r}"


# ── Invariante 5: health check siempre disponible ───────────────────────────


@settings(max_examples=5, deadline=5_000)
@given(st.none())  # No necesitamos input, pero Hypothesis requiere al menos una estrategia
def test_health_always_200(client, _none):
    """
    INVARIANTE: GET / siempre retorna 200 una vez que la app está inicializada.
    Si esto falla, la app tiene un problema fundamental de disponibilidad.
    """
    resp = client.get("/")
    assert resp.status_code == 200
