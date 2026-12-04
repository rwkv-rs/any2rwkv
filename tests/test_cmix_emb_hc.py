import pytest
import torch
from torch import nn
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5MLP
from transformers.models.rwkv.configuration_rwkv import RwkvConfig
from transformers.models.rwkv.modeling_rwkv import RwkvFeedForward

from any2rwkv.cmix import IdentityCmixSurgeon, SwiGLU2RWKVSurgeon
from any2rwkv.emb_lmhead import VocabTransplantSurgeon
from any2rwkv.emb_lmhead.vocab_transplant import VocabularyWeights
from any2rwkv.hc import AttnResSurgeon, MHCSurgeon
from any2rwkv.hc.mhc import sinkhorn
from any2rwkv.utils import SurgeryIncompleteWarning


def test_cmix_assignment_and_alignment():
    source = Qwen3_5MLP(Qwen3_5TextConfig(hidden_size=8), 12)
    assert IdentityCmixSurgeon().run(source, strict=True)[0] is source
    convert = SwiGLU2RWKVSurgeon(
        RwkvConfig(hidden_size=8, tmix_hidden_size=128, intermediate_size=12)
    )
    with pytest.warns(SurgeryIncompleteWarning, match="value.weight"):
        convert.run(source, mode="init_only")
    hidden = torch.randn(2, 8, 8)
    target, result = convert.run(source, calibration=hidden, mode="init_only", strict=True)
    assert isinstance(target, RwkvFeedForward)
    assert result.progress["final"].is_complete
    assert result.reports[-1].metrics["nmse"] < 1


class Tokenizer:
    unk_token_id = 99

    def __init__(self, vocab):
        self.vocab = vocab

    def get_vocab(self):
        return self.vocab

    def __len__(self):
        return len(self.vocab)

    def encode(self, text, **kwargs):
        return [self.vocab.get(token, self.unk_token_id) for token in text]

    def decode(self, ids, **kwargs):
        return {value: key for key, value in self.vocab.items()}[ids[0]]


def test_vocabulary_transplant_exact_and_composed():
    original = VocabularyWeights(2, 4, tied=True)
    source_tokens = Tokenizer({"a": 0, "b": 1})
    target_tokens = Tokenizer({"b": 0, "ab": 1, "a": 2})
    target, result = VocabTransplantSurgeon(source_tokens, target_tokens).run(original, strict=True)
    assert target.lm_head.weight is target.embedding.weight
    torch.testing.assert_close(target.embedding.weight[0], original.embedding.weight[1])
    torch.testing.assert_close(target.embedding.weight[1], original.embedding.weight.mean(0))
    assert result.reports[0].metrics["exact_rows"] == 2
    target_tokens = Tokenizer({"a": 0, "c": 1})
    with pytest.warns(SurgeryIncompleteWarning, match="embedding.weight"):
        VocabTransplantSurgeon(source_tokens, target_tokens).run(original)


def test_hyperconnections_preserve_duplicated_residual_and_mean_depth_attention():
    source = nn.Linear(8, 8, bias=False)
    hidden = torch.randn(2, 3, 8)
    mhc, _ = MHCSurgeon(8).run(source, strict=True)
    residual = hidden.unsqueeze(-2).expand(-1, -1, 4, -1)
    expected = (source(hidden) + hidden).unsqueeze(-2).expand_as(residual)
    torch.testing.assert_close(mhc(residual), expected)
    mixing = sinkhorn(torch.randn(4, 4))
    torch.testing.assert_close(mixing.sum(0), torch.ones(4))
    torch.testing.assert_close(mixing.sum(1), torch.ones(4))
    depth, _ = AttnResSurgeon(8).run(source, strict=True)
    torch.testing.assert_close(depth([hidden], 3 * hidden), source(2 * hidden))
