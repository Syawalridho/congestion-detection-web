import json

from .utils import to_builtin


class JsonExporter:
    def save(self, output_path, payload):
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(to_builtin(payload), f, indent=2)