"""
Stage C – Schema inspection and schema retrieval (schema linking).

``SchemaInspector`` reads the *actual* database catalogue at runtime (tables, columns,
types, primary keys, foreign keys, indexes, row counts). Nothing assumes a table exists.

``SchemaRetriever`` selects the minimum set of tables needed for a question:

1. Lexical scoring – question stems are matched against table names, column-name
   parts, business keywords and column descriptions.
2. Hints from entity extraction – tables required by recognised metrics/dimensions.
3. Optional semantic scoring – cosine similarity of sentence-transformer embeddings
   (enabled with USE_SEMANTIC_RETRIEVAL=true when the package is installed).
4. Join-path completion – shortest foreign-key paths connect the selected tables, so
   bridge tables (e.g. ``orders`` between ``customers`` and ``order_items``) are added.
"""

from __future__ import annotations

import logging
import sqlite3
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from modules.database import connect_for_inspection
from modules.nlp_processor import content_stems, stem
from modules.olist_schema import SOFT_RELATIONSHIPS, TABLE_SPEC_BY_NAME, column_description, table_description

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- data model
@dataclass
class ColumnInfo:
    name: str
    data_type: str
    not_null: bool = False
    primary_key: bool = False
    description: str = ""


@dataclass
class ForeignKey:
    table: str
    column: str
    ref_table: str
    ref_column: str

    def join_condition(self) -> str:
        return f"{self.table}.{self.column} = {self.ref_table}.{self.ref_column}"


@dataclass
class TableInfo:
    name: str
    columns: list[ColumnInfo] = field(default_factory=list)
    primary_key: list[str] = field(default_factory=list)
    foreign_keys: list[ForeignKey] = field(default_factory=list)
    indexes: list[str] = field(default_factory=list)
    row_count: int = 0
    description: str = ""

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]

    def column(self, name: str) -> ColumnInfo | None:
        lname = name.lower()
        return next((c for c in self.columns if c.name.lower() == lname), None)


@dataclass
class DatabaseSchema:
    tables: dict[str, TableInfo] = field(default_factory=dict)

    @property
    def table_names(self) -> list[str]:
        return sorted(self.tables)

    @property
    def foreign_keys(self) -> list[ForeignKey]:
        return [fk for t in self.tables.values() for fk in t.foreign_keys]

    def has_table(self, name: str) -> bool:
        return name.lower() in {t.lower() for t in self.tables}

    def get_table(self, name: str) -> TableInfo | None:
        lname = name.lower()
        return next((t for n, t in self.tables.items() if n.lower() == lname), None)

    def columns_lookup(self) -> dict[str, set[str]]:
        return {n.lower(): {c.name.lower() for c in t.columns} for n, t in self.tables.items()}


# --------------------------------------------------------------------------- inspector
class SchemaInspector:
    """Reads the database catalogue dynamically using SQLite PRAGMAs."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)

    def inspect(self, include_row_counts: bool = True) -> DatabaseSchema:
        schema = DatabaseSchema()
        with connect_for_inspection(self.db_path) as conn:
            names = [
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type IN ('table','view') "
                    "AND name NOT LIKE 'sqlite_%' ORDER BY name"
                )
            ]
            for name in names:
                schema.tables[name] = self._inspect_table(conn, name, include_row_counts)
        # Drop foreign keys whose target table was not loaded.
        for table in schema.tables.values():
            table.foreign_keys = [fk for fk in table.foreign_keys if fk.ref_table in schema.tables]
        return schema

    def _inspect_table(self, conn: sqlite3.Connection, name: str, include_row_counts: bool) -> TableInfo:
        quoted = name.replace('"', '""')
        columns, pk = [], []
        for row in conn.execute(f'PRAGMA table_info("{quoted}")'):
            col = ColumnInfo(
                name=row["name"],
                data_type=(row["type"] or "TEXT").upper(),
                not_null=bool(row["notnull"]),
                primary_key=bool(row["pk"]),
                description=column_description(name, row["name"]),
            )
            columns.append(col)
            if row["pk"]:
                pk.append((row["pk"], row["name"]))
        fks = [
            ForeignKey(table=name, column=row["from"], ref_table=row["table"], ref_column=row["to"])
            for row in conn.execute(f'PRAGMA foreign_key_list("{quoted}")')
        ]
        indexes = [row["name"] for row in conn.execute(f'PRAGMA index_list("{quoted}")')]
        row_count = conn.execute(f'SELECT COUNT(*) FROM "{quoted}"').fetchone()[0] if include_row_counts else 0
        return TableInfo(
            name=name,
            columns=columns,
            primary_key=[n for _, n in sorted(pk)],
            foreign_keys=fks,
            indexes=indexes,
            row_count=row_count,
            description=table_description(name),
        )


# --------------------------------------------------------------------------- retrieval
@dataclass
class RetrievedSchema:
    tables: list[TableInfo]
    relevant_columns: list[str]  # "table.column" items matched in the question
    join_paths: list[ForeignKey]
    table_scores: dict[str, float]
    soft_relationships: list[str] = field(default_factory=list)
    method: str = "lexical"

    @property
    def table_names(self) -> list[str]:
        return [t.name for t in self.tables]

    def to_prompt_text(self) -> str:
        """Compact DDL-like rendering of the selected schema for the LLM prompt."""
        lines: list[str] = []
        for t in self.tables:
            header = f"TABLE {t.name}  -- {t.description} (rows: {t.row_count:,})" if t.description else f"TABLE {t.name} (rows: {t.row_count:,})"
            lines.append(header)
            for c in t.columns:
                flags = []
                if c.primary_key:
                    flags.append("PK")
                fk = next((f for f in t.foreign_keys if f.column == c.name), None)
                if fk:
                    flags.append(f"FK -> {fk.ref_table}.{fk.ref_column}")
                flag_text = f" [{', '.join(flags)}]" if flags else ""
                desc = f" -- {c.description}" if c.description else ""
                lines.append(f"  {c.name} {c.data_type}{flag_text}{desc}")
            lines.append("")
        if self.join_paths:
            lines.append("JOIN RELATIONSHIPS (foreign keys):")
            for fk in self.join_paths:
                lines.append(f"  {fk.join_condition()}")
        if self.soft_relationships:
            lines.append("OTHER RELATIONSHIPS (not keys):")
            lines.extend(f"  {r}" for r in self.soft_relationships)
        return "\n".join(lines).strip()


class SemanticScorer:
    """Optional embedding-based similarity. Silently disabled if the package is unavailable."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._cache: dict[str, object] = {}
        self.available = False
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._model = SentenceTransformer(model_name)
            self.available = True
        except Exception as exc:  # ImportError, download failure, ...
            logger.info("Semantic retrieval disabled: %s", exc)

    def scores(self, question: str, documents: dict[str, str]) -> dict[str, float]:
        if not self.available or not documents:
            return {}
        from numpy import dot
        from numpy.linalg import norm

        q = self._model.encode(question)
        out = {}
        for key, doc in documents.items():
            if key not in self._cache:
                self._cache[key] = self._model.encode(doc)
            v = self._cache[key]
            out[key] = float(dot(q, v) / (norm(q) * norm(v) + 1e-9))
        return out


class SchemaRetriever:
    MAX_CORE_TABLES = 5

    def __init__(self, schema: DatabaseSchema, use_semantic: bool = False, embedding_model: str | None = None):
        self.schema = schema
        self._graph = self._build_graph()
        self._table_terms = {name: self._table_vocabulary(t) for name, t in schema.tables.items()}
        self._semantic = SemanticScorer(embedding_model) if use_semantic and embedding_model else None

    # ---- vocabulary / graph
    @staticmethod
    def _table_vocabulary(table: TableInfo) -> dict[str, set[str]]:
        spec = TABLE_SPEC_BY_NAME.get(table.name)
        name_terms = {stem(p) for p in table.name.lower().split("_")}
        keyword_terms = {stem(k) for k in spec.keywords} if spec else set()
        column_terms: dict[str, set[str]] = {}
        for c in table.columns:
            parts = {stem(p) for p in c.name.lower().split("_") if len(p) > 2}
            parts |= set(content_stems(c.description))
            column_terms[c.name] = parts
        desc_terms = set(content_stems(table.description))
        return {"name": name_terms, "keywords": keyword_terms, "description": desc_terms, **{f"col:{k}": v for k, v in column_terms.items()}}

    def _build_graph(self) -> dict[str, list[ForeignKey]]:
        graph: dict[str, list[ForeignKey]] = {n: [] for n in self.schema.tables}
        for fk in self.schema.foreign_keys:
            graph.setdefault(fk.table, []).append(fk)
            graph.setdefault(fk.ref_table, []).append(fk)
        return graph

    def shortest_join_path(self, source: str, target: str) -> list[ForeignKey] | None:
        """Breadth-first search over the (undirected) foreign-key graph."""
        if source == target:
            return []
        seen = {source}
        queue: deque[tuple[str, list[ForeignKey]]] = deque([(source, [])])
        while queue:
            node, path = queue.popleft()
            for fk in self._graph.get(node, []):
                nxt = fk.ref_table if fk.table == node else fk.table
                if nxt in seen:
                    continue
                if nxt == target:
                    return path + [fk]
                seen.add(nxt)
                queue.append((nxt, path + [fk]))
        return None

    # ---- scoring
    def score_tables(self, question: str, stems: list[str]) -> dict[str, float]:
        stem_set = set(stems)
        scores: dict[str, float] = {}
        for name, vocab in self._table_terms.items():
            score = 3.0 * len(stem_set & vocab["name"])
            score += 2.0 * len(stem_set & vocab["keywords"])
            col_hits = sum(1 for k, v in vocab.items() if k.startswith("col:") and stem_set & v)
            score += 0.5 * col_hits
            score += 0.25 * len(stem_set & vocab["description"])
            scores[name] = score
        if self._semantic and self._semantic.available:
            docs = {n: f"{n}: {t.description} Columns: {', '.join(t.column_names)}" for n, t in self.schema.tables.items()}
            for name, sim in self._semantic.scores(question, docs).items():
                scores[name] = scores.get(name, 0.0) + 4.0 * max(0.0, sim)
        return scores

    def relevant_columns(self, stems: list[str], tables: list[str], hinted: list[str]) -> list[str]:
        stem_set = set(stems)
        found: list[str] = []
        for t in tables:
            info = self.schema.tables[t]
            for c in info.columns:
                parts = {stem(p) for p in c.name.lower().split("_") if len(p) > 2} - {stem(t_) for t_ in t.split("_")}
                if parts and parts & stem_set:
                    found.append(f"{t}.{c.name}")
        for h in hinted:
            if "." in h:
                tbl, col = h.split(".", 1)
                info = self.schema.get_table(tbl)
                if info and info.column(col) and h not in found:
                    found.append(h)
        return found

    # ---- main entry point
    def retrieve(
        self,
        question: str,
        stems: list[str] | None = None,
        hint_tables: list[str] | None = None,
        hint_columns: list[str] | None = None,
    ) -> RetrievedSchema:
        if not self.schema.tables:
            return RetrievedSchema([], [], [], {}, method="empty")
        stems = stems if stems is not None else content_stems(question)
        hint_tables = [t for t in (hint_tables or []) if t in self.schema.tables]
        hint_columns = hint_columns or []
        scores = self.score_tables(question, stems)
        for t in hint_tables:
            scores[t] = scores.get(t, 0.0) + 6.0

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        best = ranked[0][1] if ranked else 0.0
        if hint_tables:
            # Entity extraction identified the needed tables; keep only strongly matching extras.
            selected = list(dict.fromkeys(hint_tables))
            selected += [n for n, s in ranked if n not in selected and s >= max(5.0, 0.6 * best) and n not in ("geolocation",)]
        else:
            selected = [n for n, s in ranked if s >= max(2.0, 0.4 * best)]
        if not selected and ranked and best > 0:
            selected = [ranked[0][0]]
        if not selected:  # nothing matched: fall back to the central fact table, if present
            selected = ["orders"] if "orders" in self.schema.tables else [ranked[0][0]]
        selected = selected[: self.MAX_CORE_TABLES]

        # Category display needs the translation table.
        if "products" in selected and "product_category_name_translation" in self.schema.tables:
            if {"categori", "category"} & set(stems) and "product_category_name_translation" not in selected:
                selected.append("product_category_name_translation")

        # Join completion: connect every selected table to the first one.
        join_paths: list[ForeignKey] = []
        final_tables = list(dict.fromkeys(selected))
        anchor = final_tables[0]
        for t in list(final_tables[1:]):
            path = self.shortest_join_path(anchor, t)
            if path is None:
                continue
            for fk in path:
                if fk not in join_paths:
                    join_paths.append(fk)
                for endpoint in (fk.table, fk.ref_table):
                    if endpoint not in final_tables:
                        final_tables.append(endpoint)
        # Also include direct FKs among selected tables not already on a path.
        for fk in self.schema.foreign_keys:
            if fk.table in final_tables and fk.ref_table in final_tables and fk not in join_paths:
                join_paths.append(fk)

        soft = [
            f"{a}.{ac} ~ {b}.{bc} ({note})"
            for a, ac, b, bc, note in SOFT_RELATIONSHIPS
            if a in final_tables and b in final_tables
        ]
        tables = [self.schema.tables[t] for t in final_tables]
        method = "lexical+semantic" if self._semantic and self._semantic.available else "lexical"
        return RetrievedSchema(
            tables=tables,
            relevant_columns=self.relevant_columns(stems, final_tables, hint_columns),
            join_paths=join_paths,
            table_scores={k: round(v, 2) for k, v in ranked},
            soft_relationships=soft,
            method=method,
        )
