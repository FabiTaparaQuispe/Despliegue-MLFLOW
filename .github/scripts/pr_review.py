"""
.github/scripts/pr_review.py — Gemini PR Reviewer (Sesión 3 · BONUS · OPCIONAL)

Uso:
  python pr_review.py <diff_file>
  # La salida es markdown que se posta como comentario en el PR.

El diff se pasa como archivo para evitar problemas con caracteres especiales
en argumentos de shell.
"""

import sys
from pathlib import Path

from google import genai

REVIEW_PROMPT = """Eres un senior engineer revisando un Pull Request de una API FastAPI
que implementa RAG (Retrieval-Augmented Generation) sobre regulaciones del sistema financiero peruano.

Tu tarea: revisar el diff adjunto y proporcionar feedback constructivo enfocado en:
1. **Seguridad**: secretos hardcodeados, permisos excesivos, inputs sin validar.
2. **Calidad de tests**: cobertura, correctitud del mock, invariantes importantes que faltan.
3. **Observabilidad**: ¿se añaden métricas relevantes? ¿los logs son informativos?
4. **Correctitud del CI**: problemas en el workflow YAML si hay cambios en .github/.
5. **Buenas prácticas ML**: determinismo, reproducibilidad, manejo de errores de LLM.

Si el diff está vacío o no hay nada significativo que comentar, di simplemente "LGTM ✅".

Sé conciso. Usa listas con bullets. Incluye snippets de código solo si son esenciales.
Responde en español.

---

DIFF A REVISAR:
{diff}
"""


def review_diff(diff_content: str) -> str:
    """Llama a Gemini para revisar el diff y retorna el review en markdown."""
    client = genai.Client()

    if not diff_content.strip():
        return "LGTM ✅ — El diff está vacío, no hay nada que revisar."

    # Truncar si el diff es muy largo (límite de tokens)
    max_diff_chars = 20_000
    if len(diff_content) > max_diff_chars:
        diff_content = (
            diff_content[:max_diff_chars] + "\n\n[... diff truncado por longitud ...]"
        )

    prompt = REVIEW_PROMPT.format(diff=diff_content)

    response = client.models.generate_content(
        model="gemini-3.1-flash-lite-preview",
        contents=prompt,
    )

    review = response.text

    # Agregar header para identificar el comentario como auto-generado
    header = (
        "## 🤖 AI Code Review — Gemini\n\n"
        "> **BONUS · OPCIONAL** — Revisión automática generada por Gemini. "
        "No reemplaza la revisión humana.\n\n"
        "---\n\n"
    )

    return header + review


def main():
    if len(sys.argv) < 2:
        print("Uso: python pr_review.py <diff_file>", file=sys.stderr)
        sys.exit(1)

    diff_file = Path(sys.argv[1])
    if not diff_file.exists():
        print(f"Error: archivo {diff_file} no encontrado", file=sys.stderr)
        sys.exit(1)

    diff_content = diff_file.read_text(encoding="utf-8", errors="replace")
    review = review_diff(diff_content)
    print(review)


if __name__ == "__main__":
    main()
