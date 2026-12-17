import random

import pytest

from olmo.eval.reproducible_mc import fallback_choice


def test_fallback_is_independent_of_order_global_rng_and_sharding():
    ids = list(range(50))
    def choices(order):
        return {i: fallback_choice(list('ABCD'), {'example_id': i}, 'mmsi_bench') for i in order}
    expected = choices(ids)
    random.seed(4)
    for _ in range(91):
        random.random()
    assert choices(list(reversed(ids))) == expected
    assert choices(ids[::2]) | choices(ids[1::2]) == expected
    assert len(set(expected.values())) == 4
    with pytest.raises(ValueError, match='stable example_id'):
        fallback_choice(list('ABCD'), {}, 'mmsi_bench')


def test_mmsi_existing_formats_and_fallback_diagnostics(monkeypatch):
    import olmo.eval.molmo_prediction_evaluators as m
    monkeypatch.setattr(m, 'global_mean', lambda x: sum(x)/len(x) if x else 0)
    monkeypatch.setattr(m, 'global_sum', sum)
    scorer = m.MMSIBenchEval()
    formats = ['B', 'b', '`B`', '(B)', 'B.', 'Answer: B', 'The answer is B.', 'B\nExplanation']
    metadata = [dict(example_id=str(i), answer_idx=1, options=['left','right','up','down'],
                     question_type=scorer.TASKS[0]) for i in range(len(formats))]
    result = scorer(metadata, {'predictions_text': formats}, None)
    assert result['all'] == 1
    assert result['fallback_count'] == 0
    result = scorer(metadata, {'predictions_text': ['???']*len(formats)}, None)
    assert result['fallback_count'] == len(formats)
    assert result['fallback_rate'] == 1


def test_long_flex_mask_address_does_not_overflow_int32(monkeypatch):
    import torch
    import olmo.torch_util as util
    class AddressMask:
        shape = (1, 65536, 65536)
        def __getitem__(self, indices):
            b, q, k = indices
            return b * self.shape[1] * self.shape[2] + q * self.shape[2] + k
    def build(mask_mod, **kwargs):
        zero = torch.tensor(0, dtype=torch.int32)
        last = torch.tensor(65535, dtype=torch.int32)
        return mask_mod(zero, zero, last, last).item()
    monkeypatch.setattr(util, 'create_block_mask', build)
    assert util.build_block_mask(AddressMask(), 'cpu') == 2**32 - 1
