"""Transplant shared vocabulary rows and initialize tokens from known pieces."""

import torch
from torch import nn

from ..utils.math_ops import least_squares
from ..utils.metrics import ErrorReport
from ..utils.protocols import ArchitectureSpec, SurgeryState
from .base import EmbLMHeadSurgeon


class VocabularyWeights(nn.Module):
    def __init__(self, size, width, *, tied, bias=False):
        super().__init__()
        self.embedding = nn.Embedding(size, width)
        self.lm_head = nn.Linear(width, size, bias=bias)
        if tied:
            self.lm_head.weight = self.embedding.weight

    def get_input_embeddings(self):
        return self.embedding

    def get_output_embeddings(self):
        return self.lm_head


class VocabTransplantSurgeon(EmbLMHeadSurgeon[nn.Module, VocabularyWeights, VocabularyWeights]):
    def __init__(self, source_tokenizer, target_tokenizer, *, tied=None, initialization="mean"):
        if initialization not in ("mean", "least_squares"):
            raise ValueError("initialization must be mean or least_squares")
        self.source_tokenizer = source_tokenizer
        self.target_tokenizer = target_tokenizer
        self.tied = tied
        self.initialization = initialization

    def step0_load_architecture(self, source):
        embedding = source.get_input_embeddings()
        head = source.get_output_embeddings()
        tied = embedding.weight is head.weight if self.tied is None else self.tied
        target = VocabularyWeights(
            len(self.target_tokenizer),
            embedding.embedding_dim,
            tied=tied,
            bias=head.bias is not None,
        ).to(embedding.weight)
        return ArchitectureSpec(type(source), target)

    @torch.no_grad()
    def step1_math_init(self, source, spec, calibration=None):
        target = spec.target
        vocab = self.source_tokenizer.get_vocab()
        embedding, head = source.get_input_embeddings(), source.get_output_embeddings()
        exact, composed = [], []
        for token, target_id in self.target_tokenizer.get_vocab().items():
            if token in vocab:
                exact.append((target_id, vocab[token]))
                continue
            text = self.target_tokenizer.decode([target_id], clean_up_tokenization_spaces=False)
            pieces = self.source_tokenizer.encode(text, add_special_tokens=False)
            if pieces and self.source_tokenizer.unk_token_id not in pieces:
                composed.append((target_id, pieces))

        matrices = [(target.embedding.weight, embedding.weight)]
        if target.lm_head.weight is not target.embedding.weight:
            matrices.append((target.lm_head.weight, head.weight))
        if head.bias is not None:
            matrices.append((target.lm_head.bias[:, None], head.bias[:, None]))
        for destination, origin in matrices:
            destination.zero_()
            if exact:
                indices, old_ids = zip(*exact, strict=True)
                destination[list(indices)] = origin[list(old_ids)]
            if not composed:
                continue
            rows = torch.stack([origin[pieces].mean(0) for _, pieces in composed])
            if self.initialization == "least_squares" and calibration is not None:
                fit_inputs, fit_targets = calibration
                rows = rows.float() @ least_squares(fit_inputs, fit_targets).T
            destination[[index for index, _ in composed]] = rows.to(destination)
        assigned = (
            set(target.state_dict())
            if len(exact) + len(composed) == len(target.embedding.weight)
            else set()
        )
        return SurgeryState(
            target,
            assigned,
            reports=[
                ErrorReport(
                    "vocabulary",
                    {
                        "exact_rows": len(exact),
                        "composed_rows": len(composed),
                        "unresolved_rows": len(target.embedding.weight)
                        - len(exact)
                        - len(composed),
                    },
                )
            ],
        )
