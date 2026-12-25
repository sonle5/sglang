"""CPU tests of recorded-text replay through DSpark's draft and accept hooks."""

import random
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from compiler_adapter import constants, text_replay

GAMMA = 5
VOCAB = 50
TAIL = VOCAB + 7


def _req(rid, prompt_len, text=None):
    custom = {}
    if text is not None:
        custom[constants.REPLAY_TEXT_KEY] = list(text)
    return SimpleNamespace(
        rid=rid,
        origin_input_ids=list(range(prompt_len)),
        sampling_params=SimpleNamespace(custom_params=custom),
    )


class _Proposer:
    def __init__(self, engine):
        self.engine = engine

    def propose(self, *args, **kwargs):
        return self.engine._propose(*args, **kwargs)


class _VerifyExecutor:
    def __init__(self, engine):
        self.engine = engine

    def accept_and_finalize(self, *args, **kwargs):
        return self.engine._finalize(*args, **kwargs)


class Engine:
    """A stand-in for DSpark's proposal and verify/accept step."""

    def __init__(self, seed, folded=False, simulate_acc_len=2.0):
        self.rng = torch.Generator().manual_seed(seed)
        self.folded = folded
        worker = SimpleNamespace(
            _proposer=_Proposer(self),
            _verify_executor=_VerifyExecutor(self),
            _simulate_acc_len=simulate_acc_len,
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
        tokens = torch.full((rows, GAMMA + 1), TAIL, dtype=torch.int64)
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


def _states(*reqs):
    return {
        req.rid: {
            "text": list(
                req.sampling_params.custom_params.get(constants.REPLAY_TEXT_KEY, [])
            ),
            "lens": len(req.origin_input_ids),
            "bonus": 0,
            "out": [0],
        }
        for req in reqs
    }


def _step_live(engine, live, states):
    lens = torch.tensor(
        [states[req.rid]["lens"] for req in live], dtype=torch.int64
    )
    bonus = torch.tensor(
        [states[req.rid]["bonus"] for req in live], dtype=torch.int64
    )
    batch = SimpleNamespace(reqs=live, seq_lens=lens, bonus=bonus)
    made = engine.worker._proposer.propose(batch=batch, device="cpu")
    drafts = made.draft_block.draft_tokens
    done = engine.worker._verify_executor.accept_and_finalize(
        folded_accept=engine.folded,
        bs=len(live),
        verify_ids_2d=made.verify_ids,
        draft_block=made.draft_block,
        draft_tokens=drafts,
        prefix_lens=lens,
    )
    for row, req in enumerate(live):
        state = states[req.rid]
        start = int(lens[row]) - len(req.origin_input_ids) + 1
        kept = int(done.num_correct_drafts[row])
        committed = done.tokens[row, : kept + 1].tolist()
        for column, token in enumerate(drafts[row].tolist()):
            position = start + column
            if 1 <= position < len(state["text"]):
                assert token == state["text"][position]
            elif position >= len(state["text"]):
                assert token < VOCAB
        for column, token in enumerate(committed):
            position = start + column
            if 1 <= position < len(state["text"]):
                assert token == state["text"][position]
            elif position >= len(state["text"]):
                assert token < VOCAB
        state["out"].extend(committed)
        state["lens"] = int(done.new_seq_lens[row])
        state["bonus"] = int(committed[-1])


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


@pytest.mark.parametrize("folded", [False, True])
def test_only_the_bonus_is_written_after_the_accepted_drafts(folded):
    text = _text(1000, 80)
    req = _req("a", 5, text)
    engine = Engine(14, folded)
    lens = torch.tensor([5], dtype=torch.int64)
    batch = SimpleNamespace(
        reqs=[req],
        seq_lens=lens,
        bonus=torch.zeros(1, dtype=torch.int64),
    )

    made = engine.worker._proposer.propose(batch=batch, device="cpu")
    done = engine.worker._verify_executor.accept_and_finalize(
        folded_accept=folded,
        bs=1,
        verify_ids_2d=made.verify_ids,
        draft_block=made.draft_block,
        draft_tokens=made.draft_block.draft_tokens,
        prefix_lens=lens,
    )

    kept = int(done.num_correct_drafts[0])
    assert kept < GAMMA
    assert done.tokens[0, :kept].tolist() == text[1 : 1 + kept]
    assert int(done.bonus_tokens[0]) == int(done.tokens[0, kept])
    assert int(done.tokens[0, kept]) == text[1 + kept]
    assert done.tokens[0, kept + 1 :].tolist() == [TAIL] * (GAMMA - kept)


@pytest.mark.parametrize("folded", [False, True])
def test_the_batch_table_rebuilds_when_its_requests_change(folded):
    first = _req("a", 5, _text(1000, 80))
    second = _req("b", 7, _text(2000, 60))
    third = _req("c", 3, _text(3000, 120))
    states = _states(first, second, third)
    engine = Engine(13, folded)

    for live in (
        [first, second],
        [second, first],
        [first],
        [first, third],
        [third, first, second],
    ):
        _step_live(engine, live, states)

    for req in (first, second, third):
        state = states[req.rid]
        assert state["out"][1:] == state["text"][1 : len(state["out"])]


def test_each_text_is_checked_once_per_request(monkeypatch):
    first = _req("a", 7, _text(1000, 60))
    second = _req("b", 11, _text(2000, 60))
    states = _states(first, second)
    checked = []
    original = text_replay._text

    def checked_text(req):
        checked.append(req.rid)
        return original(req)

    monkeypatch.setattr(text_replay, "_text", checked_text)
    engine = Engine(12, folded=False)
    for live in ([first], [first, second], [second, first], [second]):
        _step_live(engine, live, states)

    assert sorted(checked) == ["a", "b"]


def test_an_unchanged_batch_reuses_its_table(monkeypatch):
    texts = [_text(1000), _text(2000)]
    reqs = [_req("a", 7, texts[0]), _req("b", 11, texts[1])]
    builds = []
    original = torch.nn.utils.rnn.pad_sequence

    def counted(*args, **kwargs):
        builds.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch.nn.utils.rnn, "pad_sequence", counted)
    engine = Engine(17, folded=False)
    out, _ = decode(engine, reqs, 20)

    assert len(builds) == 1
    for row, text in zip(out, texts):
        assert row[1:] == text[1 : len(row)]


def test_rebinding_either_hook_point_after_install_runs_the_candidate(monkeypatch):
    text = _text(1000, 80)
    req = _req("a", 5, text)
    engine = Engine(15, folded=False)
    calls = []
    stock_propose = _Proposer.propose
    stock_finalize = _VerifyExecutor.accept_and_finalize

    def candidate_propose(self, *args, **kwargs):
        calls.append("propose")
        return stock_propose(self, *args, **kwargs)

    def candidate_finalize(self, *args, **kwargs):
        calls.append("finalize")
        return stock_finalize(self, *args, **kwargs)

    monkeypatch.setattr(_Proposer, "propose", candidate_propose)
    monkeypatch.setattr(_VerifyExecutor, "accept_and_finalize", candidate_finalize)

    out, _ = decode(engine, [req], 3)

    assert calls == ["propose", "finalize"] * 3
    assert out[0][1:] == text[1 : len(out[0])]


@pytest.mark.parametrize("simulate", [None, 0.0, -1.0, False, "0"])
def test_without_forced_acceptance_nothing_is_installed_or_declared(
    tmp_path, simulate
):
    proposer = SimpleNamespace(propose=lambda **kwargs: None)
    executor = SimpleNamespace(accept_and_finalize=lambda **kwargs: None)
    worker = SimpleNamespace(
        _proposer=proposer,
        _verify_executor=executor,
        _simulate_acc_len=simulate,
    )
    original_propose = proposer.propose
    original_finalize = executor.accept_and_finalize

    key = text_replay.install(SimpleNamespace(draft_worker=worker))

    assert key is None
    assert proposer.propose is original_propose
    assert executor.accept_and_finalize is original_finalize
    assert not hasattr(worker, "_compiler_replay_text_installed")
    text_replay.write_capability(tmp_path, 0, key)
    assert text_replay.declared_replay_key(tmp_path, 1) is None


def test_a_worker_without_forced_acceptance_configured_declares_nothing(tmp_path):
    worker = SimpleNamespace(
        _proposer=SimpleNamespace(propose=lambda **kwargs: None),
        _verify_executor=SimpleNamespace(accept_and_finalize=lambda **kwargs: None),
    )
    key = text_replay.install(SimpleNamespace(draft_worker=worker))
    assert key is None
    text_replay.write_capability(tmp_path, 0, key)
    assert text_replay.declared_replay_key(tmp_path, 1) is None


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
    worker = SimpleNamespace(
        weight_update_runners=lambda: [], _simulate_acc_len=2.0
    )
    scheduler = SimpleNamespace(draft_worker=worker)
    assert text_replay.install(scheduler) is None
    assert not hasattr(worker, "_compiler_replay_text_installed")
    assert text_replay.declared_replay_key(tmp_path, 1) is None
    text_replay.write_capability(tmp_path, 0, text_replay.install(scheduler))
    assert text_replay.declared_replay_key(tmp_path, 1) is None
    assert text_replay.install(SimpleNamespace(draft_worker=None)) is None


class _SessionProposer:
    def __init__(self, seed):
        self.rng = torch.Generator().manual_seed(seed)

    def propose(self, *, batch, **_):
        drafts = torch.randint(5000, 6000, (len(batch.reqs), GAMMA), generator=self.rng)
        return SimpleNamespace(
            draft_block=SimpleNamespace(draft_tokens=drafts),
            verify_ids=torch.cat([batch.anchor[:, None], drafts], 1),
        )


class _SessionExecutor:
    def __init__(self, seed):
        self.rng = torch.Generator().manual_seed(seed + 1)
        self.verify_epilogue = SimpleNamespace(
            future_relay=SimpleNamespace(output_tokens=torch.zeros(4096, dtype=torch.int64))
        )

    def accept_and_finalize(self, *, verify_ids_2d, pool, **_):
        rows = len(verify_ids_2d)
        kept = torch.randint(0, GAMMA + 1, (rows,), generator=self.rng)
        bonus = torch.randint(5000, 6000, (rows,), generator=self.rng)
        tokens = torch.cat(
            [verify_ids_2d[:, 1:], torch.zeros((rows, 1), dtype=torch.int64)], 1
        ).scatter_(1, kept[:, None], bonus[:, None])
        self.verify_epilogue.future_relay.output_tokens[pool] = bonus
        return SimpleNamespace(
            num_correct_drafts=kept, bonus_tokens=bonus, tokens=tokens
        )


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_sessions_commit_every_text_token_and_keep_model_tokens_elsewhere(seed):
    rng = random.Random(seed)
    worker = SimpleNamespace(
        _proposer=_SessionProposer(seed),
        _verify_executor=_SessionExecutor(seed),
        _simulate_acc_len=2.0,
    )
    assert text_replay.install(SimpleNamespace(draft_worker=worker)) == (
        constants.REPLAY_TEXT_KEY
    )
    made, live = [], []

    def new():
        number = len(made)
        text = (
            None
            if rng.random() < 0.25
            else [number * 200 + index for index in range(rng.choice([0, 1, 2, 7, 40, 150]))]
        )
        made.append(
            SimpleNamespace(
                origin_input_ids=[1] * rng.randint(1, 30),
                sampling_params=SimpleNamespace(
                    custom_params=None if text is None else {constants.REPLAY_TEXT_KEY: text}
                ),
                text=text or [],
                out=[4999],
                pool=number + 1,
            )
        )
        return made[-1]

    for _ in range(6):
        live.append(new())
    for _ in range(60):
        if rng.random() < 0.3:
            live.pop(rng.randrange(len(live)))
        while len(live) < 6 and rng.random() < 0.8:
            live.insert(rng.randint(0, len(live)), new())
        if rng.random() < 0.1:
            rng.shuffle(live)
        if not live:
            continue
        batch = SimpleNamespace(
            reqs=list(live),
            seq_lens=torch.tensor(
                [len(req.origin_input_ids) + len(req.out) - 1 for req in live]
            ),
            anchor=torch.tensor([req.out[-1] for req in live]),
            req_pool_indices=torch.tensor([req.pool for req in live]),
        )
        made_proposal = worker._proposer.propose(batch=batch, device="cpu")
        accepted = worker._verify_executor.accept_and_finalize(
            verify_ids_2d=made_proposal.verify_ids,
            pool=batch.req_pool_indices,
        )
        relay = worker._verify_executor.verify_epilogue.future_relay.output_tokens
        for row, req in enumerate(live):
            req.out.extend(
                accepted.tokens[
                    row, : int(accepted.num_correct_drafts[row]) + 1
                ].tolist()
            )
            assert int(relay[req.pool]) == req.out[-1]

    for req in made:
        for index, token in enumerate(req.out):
            if 1 <= index < len(req.text):
                assert token == req.text[index]
            else:
                assert 4999 <= token < 6000
