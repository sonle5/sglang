"""CPU tests of recorded-text replay through DSpark's draft and accept hooks."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from compiler_adapter import constants, text_replay

GAMMA = 5
VOCAB = 50


def _req(rid, prompt_len, text=None):
    custom = {}
    if text is not None:
        custom[constants.REPLAY_TEXT_KEY] = list(text)
    return SimpleNamespace(
        rid=rid,
        origin_input_ids=list(range(prompt_len)),
        sampling_params=SimpleNamespace(custom_params=custom),
    )


class Engine:
    """A stand-in for DSpark's proposal and verify/accept step."""

    def __init__(self, seed, folded=False):
        self.rng = torch.Generator().manual_seed(seed)
        self.folded = folded
        worker = SimpleNamespace(
            _proposer=SimpleNamespace(propose=self._propose),
            _verify_executor=SimpleNamespace(accept_and_finalize=self._finalize),
        )
        self.worker = worker
        self.key = text_replay.install(SimpleNamespace(draft_worker=worker))

    def _propose(self, *, batch, device="cpu", bs=None, **_):
        rows = len(batch.reqs) if bs is None else bs
        drafts = torch.randint(0, VOCAB, (rows, GAMMA), generator=self.rng)
        verify_ids = None
        if self.folded:
            verify_ids = torch.zeros((rows, GAMMA + 1), dtype=torch.int64)
            verify_ids[:, 0] = batch.bonus
            verify_ids[:, 1:] = drafts
        return SimpleNamespace(
            draft_block=SimpleNamespace(draft_tokens=drafts),
            verify_ids=verify_ids,
        )

    def _finalize(
        self,
        *,
        bs=None,
        verify_ids_2d=None,
        draft_tokens=None,
        prefix_lens=None,
        **_,
    ):
        rows = len(prefix_lens) if bs is None else bs
        kept = torch.randint(1, 4, (rows,), generator=self.rng, dtype=torch.int64)
        bonus = torch.randint(0, VOCAB, (rows,), generator=self.rng)
        tokens = torch.zeros((rows, GAMMA + 1), dtype=torch.int64)
        source = (
            verify_ids_2d[:, 1:]
            if self.folded and verify_ids_2d is not None
            else draft_tokens
        )
        for row in range(rows):
            count = int(kept[row])
            tokens[row, :count] = source[row, :count]
            tokens[row, count] = bonus[row]
        return SimpleNamespace(
            num_correct_drafts=kept,
            bonus_tokens=bonus,
            tokens=tokens,
            new_seq_lens=prefix_lens + kept + 1,
            accept_lens=kept + 1,
        )


def decode(engine, reqs, steps, *, req_pool_indices=None):
    rows = len(reqs)
    lens = torch.tensor(
        [len(req.origin_input_ids) for req in reqs], dtype=torch.int64
    )
    bonus = torch.zeros(rows, dtype=torch.int64)
    out = [[0] for _ in reqs]
    proposals = []
    for _ in range(steps):
        batch = SimpleNamespace(reqs=reqs, seq_lens=lens, bonus=bonus)
        if req_pool_indices is not None:
            batch.req_pool_indices = req_pool_indices
        made = engine.worker._proposer.propose(batch=batch, device="cpu")
        drafts = made.draft_block.draft_tokens
        proposals.append(
            {
                "lens": lens.clone(),
                "anchor": bonus.clone(),
                "drafts": drafts.clone(),
                "verify_ids": (
                    None if made.verify_ids is None else made.verify_ids.clone()
                ),
            }
        )
        done = engine.worker._verify_executor.accept_and_finalize(
            folded_accept=engine.folded,
            bs=rows,
            verify_ids_2d=made.verify_ids,
            draft_block=made.draft_block,
            draft_tokens=drafts,
            prefix_lens=lens,
        )
        for row in range(rows):
            out[row].extend(
                done.tokens[row, : int(done.num_correct_drafts[row]) + 1].tolist()
            )
        lens = done.new_seq_lens
        bonus = done.bonus_tokens
    return out, proposals


def _text(base, length=200):
    return [base + index for index in range(length)]


def _check_proposals(proposals, reqs, texts):
    for step in proposals:
        for row, (req, text) in enumerate(zip(reqs, texts)):
            start = int(step["lens"][row]) - len(req.origin_input_ids) + 1
            drafts = step["drafts"][row]
            verify_ids = step["verify_ids"]
            expected = [
                text[start + column]
                if 1 <= start + column < len(text)
                else None
                for column in range(GAMMA)
            ]
            for column, want in enumerate(expected):
                if want is not None:
                    assert int(drafts[column]) == want
            if verify_ids is not None:
                assert verify_ids[row, 0].item() == step["anchor"][row].item()
                assert verify_ids[row, 1:].tolist() == drafts.tolist()


@pytest.mark.parametrize("folded", [False, True])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_marked_requests_commit_the_recorded_text_whatever_is_sampled(folded, seed):
    texts = [_text(1000), _text(2000)]
    reqs = [_req("a", 7, texts[0]), _req("b", 11, texts[1])]
    engine = Engine(seed, folded)
    assert engine.key == constants.REPLAY_TEXT_KEY

    out, proposals = decode(engine, reqs, 40)

    for row, text in zip(out, texts):
        assert len(row) > 30
        assert row[0] == 0  # the prefill output token stays the model's own
        assert row[1:] == text[1 : len(row)]
    _check_proposals(proposals, reqs, texts)


@pytest.mark.parametrize("folded", [False, True])
def test_replay_text_indexes_output_tokens_from_zero(folded):
    # replay_text[i] is output token i of the request: output token 0 comes
    # from prefill and stays the model's own, so replay_text[0] is never
    # committed and the first decode step commits replay_text[1].
    text = [7] + [1001 + index for index in range(19)]
    req = _req("a", 5, text)
    engine = Engine(10, folded)

    out, proposals = decode(engine, [req], 3)

    assert out[0][0] == 0  # prefill's output token, the model's own
    assert text[0] not in out[0]
    assert out[0][1:] == text[1 : len(out[0])]
    first = proposals[0]
    assert int(first["drafts"][0, 0]) == text[1]
    if folded:
        assert int(first["verify_ids"][0, 0]) == int(first["anchor"][0])
        assert int(first["verify_ids"][0, 1]) == text[1]


@pytest.mark.parametrize("folded", [False, True])
def test_a_mixed_batch_commits_only_marked_rows(folded):
    marked = [_text(1000), _text(2000)]
    reqs = [
        _req("a", 7, marked[0]),
        _req("plain", 11),
        _req("c", 30, marked[1]),
    ]
    engine = Engine(4, folded)
    out, proposals = decode(engine, reqs, 30)

    assert out[0][1:] == marked[0][1 : len(out[0])]
    assert out[2][1:] == marked[1][1 : len(out[2])]
    assert all(token < VOCAB for token in out[1])
    for step in proposals:
        assert (step["drafts"][1] < VOCAB).all()
        verify_ids = step["verify_ids"]
        if verify_ids is not None:
            assert (verify_ids[1] < VOCAB).all()


@pytest.mark.parametrize("folded", [False, True])
@pytest.mark.parametrize("length", [3, 13])
def test_a_text_that_ends_keeps_the_model_tokens_without_wrapping(folded, length):
    text = _text(1000, length)
    req = _req("a", 5, text)
    engine = Engine(6, folded)

    out, proposals = decode(engine, [req], 20)

    row = out[0]
    assert row[1:length] == text[1:length]
    assert max(row[length:]) < VOCAB
    for step in proposals:
        start = int(step["lens"][0]) - len(req.origin_input_ids) + 1
        for column, token in enumerate(step["drafts"][0].tolist()):
            if 1 <= start + column < length:
                assert token == text[start + column]
            elif start + column >= length:
                assert token < VOCAB


def test_folded_static_future_relay_receives_the_forced_bonus():
    texts = [_text(1000), _text(2000)]
    reqs = [_req("a", 7, texts[0]), _req("b", 11, texts[1])]
    engine = Engine(7, folded=True)
    pool_indices = torch.tensor([5, 2], dtype=torch.int64)
    relay_tokens = torch.zeros(8, dtype=torch.int64)
    engine.worker._verify_executor.verify_epilogue = SimpleNamespace(
        future_relay=SimpleNamespace(output_tokens=relay_tokens)
    )
    lens = torch.tensor([7, 11], dtype=torch.int64)
    batch = SimpleNamespace(
        reqs=reqs,
        seq_lens=lens,
        bonus=torch.zeros(2, dtype=torch.int64),
        req_pool_indices=pool_indices,
    )

    made = engine.worker._proposer.propose(batch=batch, device="cpu")
    done = engine.worker._verify_executor.accept_and_finalize(
        folded_accept=True,
        bs=2,
        verify_ids_2d=made.verify_ids,
        draft_block=made.draft_block,
        draft_tokens=made.draft_block.draft_tokens,
        prefix_lens=lens,
    )

    for row, text in enumerate(texts):
        bonus_index = 1 + int(done.num_correct_drafts[row])
        assert int(done.bonus_tokens[row]) == text[bonus_index]
        assert int(relay_tokens[int(pool_indices[row])]) == text[bonus_index]
    assert int(relay_tokens[0]) == 0


def test_two_ranks_install_independently_and_declare_together(tmp_path):
    first_text = _text(1000)
    second_text = _text(2000)
    first = Engine(8, folded=False)
    second = Engine(9, folded=True)
    assert first.key == second.key == constants.REPLAY_TEXT_KEY

    text_replay.write_capability(tmp_path, 0, first.key)
    assert text_replay.declared_replay_key(tmp_path, 2) is None
    text_replay.write_capability(tmp_path, 1, second.key)
    assert text_replay.declared_replay_key(tmp_path, 2) == constants.REPLAY_TEXT_KEY
    text_replay.write_capability(tmp_path, 1, "another_key")
    assert text_replay.declared_replay_key(tmp_path, 2) is None

    first_out, _ = decode(first, [_req("a", 3, first_text)], 12)
    second_out, _ = decode(second, [_req("b", 19, second_text)], 12)
    assert first_out[0][1:] == first_text[1 : len(first_out[0])]
    assert second_out[0][1:] == second_text[1 : len(second_out[0])]


def test_an_engine_without_the_hook_point_declares_nothing(tmp_path):
    worker = SimpleNamespace(weight_update_runners=lambda: [])
    scheduler = SimpleNamespace(draft_worker=worker)
    assert text_replay.install(scheduler) is None
    assert not hasattr(worker, "_compiler_replay_text_installed")
    assert text_replay.declared_replay_key(tmp_path, 1) is None
    text_replay.write_capability(tmp_path, 0, text_replay.install(scheduler))
    assert text_replay.declared_replay_key(tmp_path, 1) is None
    assert text_replay.install(SimpleNamespace(draft_worker=None)) is None
