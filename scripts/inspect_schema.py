"""
Print the live database schema (tables, columns, types, keys, indexes, row counts).

Usage:
    python scripts/inspect_schema.py            # human-readable
    python scripts/inspect_schema.py --json     # machine-readable
    python scripts/inspect_schema.py --mermaid  # Mermaid ER diagram
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import settings  # noqa: E402
from modules.database import DatabaseNotFoundError  # noqa: E402
from modules.schema_retriever import DatabaseSchema, SchemaInspector  # noqa: E402


def to_dict(schema: DatabaseSchema) -> dict:
    return {
        name: {
            "row_count": t.row_count,
            "description": t.description,
            "primary_key": t.primary_key,
            "columns": [{"name": c.name, "type": c.data_type, "not_null": c.not_null, "description": c.description} for c in t.columns],
            "foreign_keys": [{"column": f.column, "references": f"{f.ref_table}.{f.ref_column}"} for f in t.foreign_keys],
            "indexes": t.indexes,
        }
        for name, t in schema.tables.items()
    }


def to_mermaid(schema: DatabaseSchema) -> str:
    lines = ["erDiagram"]
    for name, t in schema.tables.items():
        lines.append(f"    {name} {{")
        for c in t.columns:
            key = " PK" if c.primary_key else (" FK" if any(f.column == c.name for f in t.foreign_keys) else "")
            lines.append(f"        {c.data_type.lower() or 'text'} {c.name}{key}")
        lines.append("    }")
    for fk in schema.foreign_keys:
        lines.append(f'    {fk.ref_table} ||--o{{ {fk.table} : "{fk.column}"')
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect the olist.db schema.")
    parser.add_argument("--db", type=Path, default=settings.database_path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--json", action="store_true")
    group.add_argument("--mermaid", action="store_true")
    args = parser.parse_args(argv)
    try:
        schema = SchemaInspector(args.db).inspect()
    except DatabaseNotFoundError as exc:
        print(exc)
        return 1
    if args.json:
        print(json.dumps(to_dict(schema), indent=2))
    elif args.mermaid:
        print(to_mermaid(schema))
    else:
        for name, t in schema.tables.items():
            print(f"\n{name}  ({t.row_count:,} rows)  PK={t.primary_key}")
            for c in t.columns:
                print(f"   {c.name:32s} {c.data_type:8s} {c.description}")
            for f in t.foreign_keys:
                print(f"   FK {f.column} -> {f.ref_table}.{f.ref_column}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
