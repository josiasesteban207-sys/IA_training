"""Validation for JSONL conversational fine-tuning datasets."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

_ALLOWED_ROLES = {"system", "user", "assistant"}


def inspect_chat_jsonl(path: str | Path, *, max_records: int | None = None) -> dict[str, Any]:
    """Validate a local JSONL chat dataset without retaining message contents.

    Each line must be {"messages": [{"role": ..., "content": ...}, ...]}.
    Tool messages and arbitrary executable metadata are intentionally unsupported
    in this initial supervised fine-tuning format.
    """
    source = Path(path).expanduser().resolve(strict=True)
    if not source.is_file():
        raise ValueError("El dataset conversacional debe ser un archivo.")
    if max_records is not None and (isinstance(max_records, bool) or not isinstance(max_records, int) or max_records < 1):
        raise ValueError("max_records debe ser un entero positivo o None.")
    conversations = 0
    messages_total = 0
    role_counts: Counter[str] = Counter()
    bytes_total = 0
    with source.open("rb") as raw:
        for line_number, raw_line in enumerate(raw, start=1):
            bytes_total += len(raw_line)
            if not raw_line.strip():
                continue
            if max_records is not None and conversations >= max_records:
                break
            try:
                item = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValueError(f"JSONL inválido en la línea {line_number}: {error}") from error
            if not isinstance(item, dict) or set(item) - {"messages", "metadata"}:
                raise ValueError(f"Registro no válido en línea {line_number}: claves inesperadas.")
            messages = item.get("messages")
            if not isinstance(messages, list) or len(messages) < 2:
                raise ValueError(f"Se requieren al menos dos mensajes en línea {line_number}.")
            roles = []
            for message in messages:
                if not isinstance(message, dict) or set(message) != {"role", "content"}:
                    raise ValueError(f"Mensaje no válido en línea {line_number}.")
                role, content = message["role"], message["content"]
                if not isinstance(role, str) or role not in _ALLOWED_ROLES:
                    raise ValueError(f"Rol no permitido en línea {line_number}: {role!r}.")
                if not isinstance(content, str) or not content.strip():
                    raise ValueError(f"Contenido vacío o no textual en línea {line_number}.")
                roles.append(role)
            if "system" in roles[1:]:
                raise ValueError(f"El mensaje system solo puede aparecer al inicio, línea {line_number}.")
            if roles[0] == "system":
                roles = roles[1:]
            if not roles or roles[0] != "user" or roles[-1] != "assistant":
                raise ValueError(f"La conversación debe iniciar con user y terminar con assistant, línea {line_number}.")
            if any(left == right for left, right in zip(roles, roles[1:])):
                raise ValueError(f"Los roles deben alternarse en línea {line_number}.")
            conversations += 1
            messages_total += len(messages)
            role_counts.update(message["role"] for message in messages)
    if conversations == 0:
        raise ValueError("El dataset no contiene conversaciones válidas.")
    return {
        "schema_version": 1,
        "format": "chat_jsonl_messages_v1",
        "file_name": source.name,
        "conversations": conversations,
        "messages": messages_total,
        "role_counts": dict(sorted(role_counts.items())),
        "bytes_scanned": bytes_total,
        "content_retained": False,
        "truncated_scan": max_records is not None and conversations >= max_records,
    }
