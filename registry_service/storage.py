from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from registry_service.ann_index import ANNConfig, HNSWIndex
from registry_service.config import CONFIG


@dataclass
class AgentRecord:
    agent_id: int
    agent_url: str
    domain: str
    active_lsh_signature: str
    passive_lsh_signature: str
    active_embedding: np.ndarray
    passive_embedding: np.ndarray
    lsh_version: str
    protocol_version: str
    embed_model_version: str
    category_schema_version: str
    ann_label: int


class RegistryStorage:
    def __init__(self) -> None:
        ann_cfg = ANNConfig(
            dim=CONFIG.embedding_dim,
            m=CONFIG.ann_m,
            ef_construction=CONFIG.ann_ef_construction,
            ef_search=CONFIG.ann_ef_search,
        )
        self.index = HNSWIndex(ann_cfg)
        self._records_by_id: dict[int, AgentRecord] = {}
        self._agent_url_to_id: dict[str, int] = {}
        self._ann_label_to_agent_id: dict[int, int] = {}
        self._next_agent_id = 1

    def upsert_agent(
        self,
        agent_url: str,
        domain: str,
        active_lsh_signature: str,
        passive_lsh_signature: str,
        active_embedding: np.ndarray,
        passive_embedding: np.ndarray,
        lsh_version: str,
        protocol_version: str,
        embed_model_version: str,
        category_schema_version: str,
    ) -> int:
        existing = self._agent_url_to_id.get(agent_url)
        if existing is not None:
            return existing

        ann_label = self.index.add(active_embedding)
        agent_id = self._next_agent_id
        self._next_agent_id += 1

        record = AgentRecord(
            agent_id=agent_id,
            agent_url=agent_url,
            domain=domain,
            active_lsh_signature=active_lsh_signature,
            passive_lsh_signature=passive_lsh_signature,
            active_embedding=active_embedding,
            passive_embedding=passive_embedding,
            lsh_version=lsh_version,
            protocol_version=protocol_version,
            embed_model_version=embed_model_version,
            category_schema_version=category_schema_version,
            ann_label=ann_label,
        )
        self._records_by_id[agent_id] = record
        self._agent_url_to_id[agent_url] = agent_id
        self._ann_label_to_agent_id[ann_label] = agent_id
        return agent_id

    def get_by_ann_labels(self, labels: list[int]) -> list[AgentRecord]:
        out: list[AgentRecord] = []
        for label in labels:
            agent_id = self._ann_label_to_agent_id.get(label)
            if agent_id is None:
                continue
            rec = self._records_by_id.get(agent_id)
            if rec is not None:
                out.append(rec)
        return out

    def list_agents(self) -> list[AgentRecord]:
        return [self._records_by_id[agent_id] for agent_id in sorted(self._records_by_id.keys())]


STORAGE = RegistryStorage()
