import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class PathsConfig:
    dataset_path: Path
    artifacts_dir: Path
    rag_index_dir: Path
    sft_output_dir: Path
    grpo_output_dir: Path
    sft_dataset_path: Path
    grpo_tasks_path: Path

    @classmethod
    def from_dict(cls, data: Dict[str, str]) -> "PathsConfig":
        return cls(
            dataset_path=Path(data["dataset_path"]),
            artifacts_dir=Path(data["artifacts_dir"]),
            rag_index_dir=Path(data["rag_index_dir"]),
            sft_output_dir=Path(data["sft_output_dir"]),
            grpo_output_dir=Path(data["grpo_output_dir"]),
            sft_dataset_path=Path(data["sft_dataset_path"]),
            grpo_tasks_path=Path(data["grpo_tasks_path"]),
        )

    def ensure(self) -> None:
        for path in [
            self.artifacts_dir,
            self.rag_index_dir,
            self.sft_output_dir,
            self.grpo_output_dir,
            self.sft_dataset_path.parent,
            self.grpo_tasks_path.parent,
        ]:
            path.mkdir(parents=True, exist_ok=True)


@dataclass
class ModelConfig:
    base_model: str
    bge_embedding: str
    llm_reranker: str
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    target_modules: List[str]
    max_seq_length: int


@dataclass
class DataConfig:
    sample_rate: float
    max_records: Optional[int]
    max_ingredients: int
    max_steps: int
    persona_templates: List[str] = field(default_factory=list)


@dataclass
class TrainingConfig:
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    learning_rate: float
    num_train_epochs: int
    max_steps: Optional[int]
    warmup_ratio: float
    logging_steps: int
    save_steps: int
    bf16: bool = False


@dataclass
class GRPOConfig:
    num_generations: int
    reward_weights: Dict[str, float]


@dataclass
class RAGConfig:
    index_batch_size: int
    query_top_k: int
    rerank_top_k: int


@dataclass
class ProjectConfig:
    paths: PathsConfig
    models: ModelConfig
    data: DataConfig
    training: TrainingConfig
    grpo: GRPOConfig
    rag: RAGConfig

    @classmethod
    def load(cls, path: str) -> "ProjectConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        cfg = cls(
            paths=PathsConfig.from_dict(raw["paths"]),
            models=ModelConfig(**raw["models"]),
            data=DataConfig(**raw["data"]),
            training=TrainingConfig(**raw["training"]),
            grpo=GRPOConfig(**raw["grpo"]),
            rag=RAGConfig(**raw["rag"]),
        )
        cfg.paths.ensure()
        return cfg
