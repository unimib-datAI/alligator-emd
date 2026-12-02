import asyncio
import math
import traceback
from collections import Counter, defaultdict
from typing import Any, Dict, List, Mapping, Set, Union

import pandas as pd
from pymongo import UpdateOne

from alligator.database import DatabaseAccessMixin
from alligator.feature import Feature
from alligator.fetchers import CandidateFetcher, LiteralFetcher, ObjectFetcher
from alligator.log import get_logger
from alligator.mongo import MongoWrapper
from alligator.types import Candidate, Entity, RowData
from alligator.utils import ColumnHelper, clean_str

# Reciprocal rank fusion constant (Cormack et al., 2009)
RRF_K = 60
# An exact-lookup candidate this similar to the mention (LamAPI ed_score) is a name match
NAME_MATCH_ED_SCORE = 0.9
# Column type inference: types of each mention's top candidates, kept if shared by enough mentions
TYPE_SUPPORT_TOP_K = 5
MIN_TYPE_SUPPORT = 0.3
MAX_COLUMN_TYPES = 3
# Only the top of each type-restricted list is fused: an inferred type can be noise (e.g.
# "television series episode" for a column of countries, whose lookups are full of episodes
# named "Russia"), and a whole list of it would push the right entity out of the LLM's options
TYPED_TOP_K = 5


class RowBatchProcessor(DatabaseAccessMixin):
    """
    Extracted logic for process_rows_batch (and associated scoring helpers).
    Takes the Alligator instance so we can reference .mongo_wrapper, .feature, etc.
    """

    def __init__(
        self,
        dataset_name: str,
        table_name: str,
        candidate_fetcher: CandidateFetcher,
        feature: Feature | None = None,
        object_fetcher: ObjectFetcher | None = None,
        literal_fetcher: LiteralFetcher | None = None,
        max_candidates_in_result: int = 5,
        fuzzy_retry: bool = False,
        column_type_retrieval: bool = False,
        column_types: Mapping[str, Union[str, List[str]]] | None = None,
        **kwargs,
    ):
        self.dataset_name = dataset_name
        self.table_name = table_name
        self.candidate_fetcher = candidate_fetcher
        self.feature = feature
        self.object_fetcher = object_fetcher
        self.literal_fetcher = literal_fetcher
        self.max_candidates_in_result = max_candidates_in_result
        self.fuzzy_retry = fuzzy_retry
        self.column_type_retrieval = column_type_retrieval
        # Process column_types to ensure they are all lists
        self.column_types = {}
        if column_types:
            for col, types_value in column_types.items():
                if isinstance(types_value, str):
                    self.column_types[col] = [types_value]
                elif isinstance(types_value, list):
                    self.column_types[col] = types_value
                else:
                    self.column_types[col] = []
        self._db_name = kwargs.get("db_name", "alligator_db")
        self._mongo_uri = kwargs.get("mongo_uri", "mongodb://gator-mongodb:27017")
        self.input_collection = kwargs.get("input_collection", "input_data")
        self.candidate_collection = kwargs.get("candidate_collection", "candidates")
        self.mongo_wrapper = MongoWrapper(self._mongo_uri, self._db_name)
        self.logger = get_logger("processors")

    def _map_ner_type(self, raw_ner: object) -> str | None:
        """Normalize various NER labels to one of LOC, ORG, PERS, OTHERS or None.

        Examples handled: 'LOCATION', 'loc', 'GPE' -> 'LOC';
        'ORGANIZATION', 'org' -> 'ORG';
        'PERSON', 'PER' -> 'PERS'; everything else -> 'OTHERS'.
        """
        if raw_ner is None:
            return None
        try:
            s = str(raw_ner).strip().lower()
        except Exception:
            return None

        if not s:
            return None

        if any(k in s for k in ("loc", "location", "gpe", "place", "geo")):
            return "LOC"
        if any(k in s for k in ("org", "organization", "organisation", "company", "institution")):
            return "ORG"
        if any(k in s for k in ("person", "pers", "per", "name")):
            return "PERS"

        return "OTHERS"

    async def process_rows_batch(self, docs):
        """
        Orchestrates the overall flow:
          1) Extract entities and row data
          2) Fetch and enhance candidates
          3) Process and save results
        """
        try:
            # 1) Extract entities and row data
            entities, row_data_list = self._extract_entities(docs)

            # 2) Fetch initial candidates in one batch
            candidates = await self._fetch_all_candidates(entities)

            # 3) Process each row and update DB
            await self._process_rows(row_data_list, candidates)

        except Exception:
            self.mongo_wrapper.log_to_db(
                "ERROR", "Error processing batch of rows", traceback.format_exc()
            )

    def _extract_entities(self, docs) -> tuple[List[Entity], List[RowData]]:
        """
        Extract entities and row data from documents.
        """
        entities = []
        row_data_list = []

        for doc in docs:
            row = doc["data"]
            cleaned_row = [clean_str(str(cell)) for cell in row]
            ne_columns = doc["classified_columns"].get("NE", {})
            lit_columns = doc["classified_columns"].get("LIT", {})
            context_columns = doc.get("context_columns", [])
            correct_qids = doc.get("correct_qids", {})
            row_index = doc.get("row_id")

            # Create row data
            row_data = RowData(
                doc_id=doc["_id"],
                row=cleaned_row,
                ne_columns=ne_columns,
                lit_columns=lit_columns,
                context_columns=context_columns,
                correct_qids=correct_qids,
                row_index=row_index,
            )
            row_data_list.append(row_data)

            # Extract entities from this row
            for col_idx, ner_type in ne_columns.items():
                normalized_col = ColumnHelper.normalize(col_idx)
                if not ColumnHelper.is_valid_index(normalized_col, len(row)):
                    continue

                cell_value = cleaned_row[ColumnHelper.to_int(normalized_col)]
                if not cell_value or pd.isna(cell_value):
                    continue

                qids = correct_qids.get(f"{row_index}-{normalized_col}", [])
                mapped_ner = self._map_ner_type(ner_type)
                entity = Entity(
                    value=cell_value,
                    row_index=row_index,
                    col_index=normalized_col,
                    correct_qids=qids,
                    fuzzy=False,
                    ner_type=mapped_ner,
                )
                entities.append(entity)

        return entities, row_data_list

    async def _fetch_all_candidates(self, entities: List[Entity]) -> Dict[str, List[Candidate]]:
        """
        Fetch candidates for all entities, with fuzzy retry for poor results.
        Now optimized to fetch only distinct mentions per batch.
        """
        fetch_groups = set()
        for entity in entities:
            qids_key = tuple(sorted(entity.correct_qids)) if entity.correct_qids else ()
            # Get column types for this entity's column
            column_types = self.column_types.get(entity.col_index, [])
            types_key = tuple(sorted(column_types))
            ner_key = entity.ner_type or ""
            fetch_key = (entity.value, entity.fuzzy, qids_key, types_key, ner_key)
            fetch_groups.add(fetch_key)

        unique_entities = []
        unique_fuzzies = []
        unique_qids = []
        unique_types = []
        unique_ner_types = []
        for value, fuzzy, qids_tuple, types_tuple, ner_type in fetch_groups:
            unique_entities.append(value)
            unique_fuzzies.append(fuzzy)
            unique_qids.append(list(qids_tuple))
            unique_types.append(list(types_tuple))
            unique_ner_types.append(ner_type if ner_type != "" else None)

        self.logger.info(
            f"Fetching candidates for {len(unique_entities)} distinct mentions "
            f"(from {len(entities)} total entities)"
        )

        initial_results = await self.candidate_fetcher.fetch_candidates_batch(
            entities=unique_entities,
            fuzzies=unique_fuzzies,
            qids=unique_qids,
            types=unique_types,
            ner_types=unique_ner_types,
        )

        retry_fetch_groups = set()
        for value, fuzzy, qids_tuple, types_tuple, ner_type in fetch_groups:
            retrieved_candidates = initial_results.get(value, [])
            if self.fuzzy_retry and not fuzzy and not self._has_name_match(retrieved_candidates):
                retry_key = (
                    value,
                    True,
                    qids_tuple,
                    types_tuple,
                    ner_type,
                )  # fuzzy=True for retry
                retry_fetch_groups.add(retry_key)

        fuzzy_mentions: Set[str] = set()
        if retry_fetch_groups:
            retry_entities = []
            retry_fuzzies = []
            retry_qids = []
            retry_types = []
            retry_ner_types = []
            for value, fuzzy, qids_tuple, types_tuple, ner_type in retry_fetch_groups:
                retry_entities.append(value)
                retry_fuzzies.append(fuzzy)
                retry_qids.append(list(qids_tuple))
                retry_types.append(list(types_tuple))
                retry_ner_types.append(ner_type if ner_type != "" else None)

            self.logger.info(f"Performing fuzzy retry for {len(retry_entities)} distinct mentions")

            retry_results = await self.candidate_fetcher.fetch_candidates_batch(
                entities=retry_entities,
                fuzzies=retry_fuzzies,
                qids=retry_qids,
                types=retry_types,
                ner_types=retry_ner_types,
            )

            # Keep the exact hits too: a fuzzy lookup can drop an exact match further down
            for value in retry_entities:
                if value in retry_results:
                    initial_results[value] = self._fuse(
                        [initial_results.get(value, []), retry_results[value]]
                    )
                    fuzzy_mentions.add(value)

        if self.column_type_retrieval:
            await self._add_column_type_candidates(entities, initial_results, fuzzy_mentions)

        # Convert to Candidate objects (reuse results for all entities with same mention)
        candidates: Dict[str, List[Candidate]] = defaultdict(list)
        for mention, candidates_list in initial_results.items():
            for candidate in candidates_list:
                candidate_dict: Dict[str, Any] = {"features": {}}
                for key, value in candidate.items():
                    if self.feature is not None and key in self.feature.selected_features:
                        candidate_dict["features"][key] = value
                    else:
                        candidate_dict[key] = value
                candidates[mention].append(Candidate.from_dict(candidate_dict))

        return candidates

    @staticmethod
    def _has_name_match(candidates: List[dict]) -> bool:
        """Whether an exact lookup found a candidate whose name matches the mention."""
        scores = [c["ed_score"] for c in candidates if c.get("ed_score") is not None]
        if not scores:
            # Endpoints without edit-distance scores: only an empty result is a miss
            return bool(candidates)
        return max(scores) >= NAME_MATCH_ED_SCORE

    @staticmethod
    def _fuse(ranked_lists: List[List[dict]]) -> List[dict]:
        """Merge candidate lists with reciprocal rank fusion; ties keep first-seen order."""
        scores: Dict[str, float] = defaultdict(float)
        first_seen: Dict[str, dict] = {}
        for ranked in ranked_lists:
            for rank, cand in enumerate(ranked, 1):
                cid = cand.get("id")
                if not cid:
                    continue
                scores[cid] += 1.0 / (RRF_K + rank)
                first_seen.setdefault(cid, cand)
        return sorted(first_seen.values(), key=lambda c: -scores[c["id"]])

    async def _add_column_type_candidates(
        self,
        entities: List[Entity],
        results: Dict[str, List[dict]],
        fuzzy_mentions: Set[str],
    ) -> None:
        """
        Infer each NE column's dominant types from the top candidates of its mentions, look
        the mentions up again restricted to each of those types and fuse the lists into
        `results`. A same-name entity of the right kind ranked far down (e.g. a municipality
        of Cuba called "Florida") moves up next to the column's other entities.
        Columns with user-given types are skipped: their lookups are already restricted.
        """
        mentions_by_col: Dict[str, Dict[str, str | None]] = defaultdict(dict)
        for entity in entities:
            if not self.column_types.get(entity.col_index):
                mentions_by_col[entity.col_index][entity.value] = entity.ner_type

        lookups = []  # (mentions, ner types, type QID)
        for col, mentions in mentions_by_col.items():
            if len(mentions) < 2:
                continue
            support: Counter = Counter()
            for mention in mentions:
                support.update(
                    {
                        t["id"]
                        for c in results.get(mention, [])[:TYPE_SUPPORT_TOP_K]
                        for t in (c.get("types") or [])
                        if t and t.get("id")
                    }
                )
            min_support = max(2, math.ceil(MIN_TYPE_SUPPORT * len(mentions)))
            col_types = [
                t for t, n in support.most_common(MAX_COLUMN_TYPES) if n >= min_support
            ]
            if col_types:
                self.logger.info(
                    f"Column {col}: re-querying {len(mentions)} mentions with types {col_types}"
                )
            for type_id in col_types:
                lookups.append((list(mentions), list(mentions.values()), type_id))

        if not lookups:
            return

        typed_results = await asyncio.gather(
            *(
                self.candidate_fetcher.fetch_candidates_batch(
                    entities=mentions,
                    fuzzies=[m in fuzzy_mentions for m in mentions],
                    qids=[[] for _ in mentions],
                    types=[[type_id] for _ in mentions],
                    ner_types=ner_types,
                )
                for mentions, ner_types, type_id in lookups
            )
        )

        # A type filter that still fills the whole limit did not narrow anything down
        limit = getattr(self.candidate_fetcher, "num_candidates", None)
        extra: Dict[str, List[List[dict]]] = defaultdict(list)
        for (mentions, _, _), typed in zip(lookups, typed_results):
            for mention in mentions:
                cands = typed.get(mention) or []
                if cands and (not limit or len(cands) < limit):
                    extra[mention].append(cands[:TYPED_TOP_K])

        for mention, lists in extra.items():
            results[mention] = self._fuse([results.get(mention, [])] + lists)

    async def _process_rows(
        self, row_data_list: List[RowData], candidates: Dict[str, List[Candidate]]
    ):
        bulk_cand = []
        bulk_input = []
        db = self.get_db()

        """Process each row and update database."""
        for row_data in row_data_list:
            entity_ids = set()
            candidates_by_col = {}
            row_value = " ".join(str(v) for v in row_data.row)
            for col_idx, ner_type in row_data.ne_columns.items():
                normalized_col = ColumnHelper.normalize(col_idx)
                if not ColumnHelper.is_valid_index(normalized_col, len(row_data.row)):
                    continue

                cell_value = row_data.row[ColumnHelper.to_int(normalized_col)]
                if not cell_value or pd.isna(cell_value):
                    continue

                mention_candidates = candidates.get(cell_value, [])
                if mention_candidates:
                    candidates_by_col[normalized_col] = mention_candidates
                    for cand in mention_candidates:
                        if cand.id:
                            entity_ids.add(cand.id)

                # Process each entity in the row
                self._compute_features(row_value, mention_candidates)

            # Enhance with additional features if possible
            if self.object_fetcher and self.literal_fetcher:
                await self._enhance_with_lamapi_features(row_data, entity_ids, candidates_by_col)

            # Update the status in the input collection
            bulk_input.append(
                UpdateOne(
                    {"_id": row_data.doc_id},
                    {
                        "$set": {
                            "status": "DONE",
                            "rank_status": "TODO",
                            "rerank_status": "TODO",
                        }
                    },
                )
            )

            # Store candidates in separate normalized documents
            for col_id, col_candidates in candidates_by_col.items():
                # Create one document per column
                bulk_cand.append(
                    UpdateOne(
                        {
                            "row_id": str(row_data.row_index),
                            "col_id": str(col_id),
                            "owner_id": row_data.doc_id,
                        },
                        {"$set": {"candidates": [c.to_dict() for c in col_candidates]}},
                        upsert=True,
                    )
                )
        bulk_batch_size = 8192
        if bulk_cand:
            for i in range(0, len(bulk_cand), bulk_batch_size):
                db[self.candidate_collection].bulk_write(
                    bulk_cand[i : i + bulk_batch_size], ordered=False
                )

        if bulk_input:
            for i in range(0, len(bulk_input), bulk_batch_size):
                db[self.input_collection].bulk_write(
                    bulk_input[i : i + bulk_batch_size], ordered=False
                )

    def _compute_features(self, row_value: str, candidates: List[Candidate]):
        """Process entities by computing features. Feature computation
        is done in-place over the candidates."""

        if self.feature is not None:
            self.feature.process_candidates(candidates, row_value)

    async def _enhance_with_lamapi_features(
        self,
        row_data: RowData,
        entity_ids: Set[str],
        candidates_by_col: Dict[str, List[Candidate]],
    ):
        """Enhance candidates with LAMAPI features."""

        # Fetch external data
        objects_data = None
        if self.object_fetcher:
            objects_data = await self.object_fetcher.fetch_objects(list(entity_ids))

        literals_data = None
        if self.literal_fetcher:
            literals_data = await self.literal_fetcher.fetch_literals(list(entity_ids))

        if objects_data is not None and self.feature is not None:
            self.feature.compute_entity_entity_relationships(candidates_by_col, objects_data)

        if literals_data is not None and self.feature is not None:
            self.feature.compute_entity_literal_relationships(
                candidates_by_col, row_data.lit_columns, row_data.row, literals_data
            )
