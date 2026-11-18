import json


def extract_json_object(text: str) -> dict | None:
    """Devolve o objeto JSON contido no texto de um modelo, ou None se não houver um válido.

    Os modelos costumam acrescentar texto antes ou depois do JSON (por exemplo, uma cerca de código).
    """
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        # strict=False aceita quebras de linha cruas dentro de textos (por exemplo, no «motivo» da rubrica).
        data = json.loads(text[start : end + 1], strict=False)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None
