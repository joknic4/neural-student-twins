"""Testovi za neuronskog blizanca: tokenizer, serijalizacija, maska, model, overfit, parse_output."""
import pytest
import torch

from twins.nn.data import collate, load_examples, loss_mask
from twins.nn.model import TwinConfig, TwinTransformer, masked_loss
from twins.nn.serialize import grade_output, parse_output
from twins.nn.tokenizer import CharTokenizer

from conftest import ROOT

DATASET = ROOT / "datasets" / "frcsub_v1"
EXPECTED = ("<S> 0 1 0 0 0 0 1 0 <T> <subtract> 4 3/6 - 3 5/6 <A> "
            "(4-3)+(3/6-5/6) ; (4-3)+(9/6-5/6) ; (4-3)+4/6 ; 1 4/6 <EOS>")


@pytest.fixture(scope="module")
def examples():
    if not (DATASET / "tasks.parquet").exists():
        pytest.skip("dataset još nije generisan (notebook 05)")
    return load_examples(DATASET)


@pytest.fixture(scope="module")
def tokenizer(examples):
    return CharTokenizer.build(examples.frame["text"])


def test_tokenizer_roundtrip(examples, tokenizer):
    for text in examples.frame["text"].sample(2000, random_state=0):
        assert tokenizer.decode(tokenizer.encode(text)) == text
    assert tokenizer.decode(tokenizer.encode(EXPECTED)) == EXPECTED


def test_serialization_of_known_row(examples):
    frame = examples.frame
    row = frame[(frame["student_id"] == "st01201") & (frame["task_id"] == "FS08_0027")].iloc[0]
    assert row["text"] == EXPECTED
    steps, answer = parse_output(row["completion"])
    assert answer == "1 4/6" == row["answer"]


def test_last_segment_is_always_answer(examples):
    frame = examples.frame.sample(20000, random_state=1)
    for completion, answer in zip(frame["completion"], frame["answer"]):
        assert parse_output(completion)[1] == answer


def test_grade_output_matches_generator(examples):
    frame = examples.frame.drop_duplicates(["task_id", "completion"]).sample(5000, random_state=2)
    for task_id, completion, correct in zip(frame["task_id"], frame["completion"], frame["correct"]):
        steps, answer = parse_output(completion)
        assert grade_output(examples.tasks[task_id], steps, answer) == correct


def test_loss_mask(tokenizer):
    short = tokenizer.encode("<S> 1 <T> <reduce> 2/4 <A> 1/2 <EOS>")
    long = tokenizer.encode(EXPECTED)
    x, y, mask = collate([short, long], tokenizer.pad_id, tokenizer.answer_id)
    for row, ids in enumerate([short, long]):
        answer_at = ids.index(tokenizer.answer_id)
        # Cilj na poziciji i je token i + 1: sve do i uključujući <A> ima masku 0.
        assert mask[row, :answer_at].sum() == 0
        assert mask[row, answer_at:len(ids) - 1].eq(1).all()
        assert mask[row, len(ids) - 1:].sum() == 0          # padding
    assert loss_mask(short, tokenizer.answer_id)[:short.index(tokenizer.answer_id) + 1] == \
        [0] * (short.index(tokenizer.answer_id) + 1)


def test_model_shape_and_causality():
    torch.manual_seed(0)
    model = TwinTransformer(TwinConfig(vocab_size=30, context=40)).eval()
    ids = torch.randint(0, 30, (3, 20))
    logits = model(ids)
    assert logits.shape == (3, 20, 30)
    changed = ids.clone()
    changed[:, 15] = (changed[:, 15] + 1) % 30
    assert torch.allclose(model(changed)[:, :15], logits[:, :15], atol=1e-6)
    assert not torch.allclose(model(changed)[:, 15:], logits[:, 15:])


def test_overfit_small_set(examples, tokenizer):
    torch.manual_seed(0)
    texts = examples.frame["text"].sample(32, random_state=3).tolist()
    batch = [tokenizer.encode(t) for t in texts]
    x, y, mask = collate(batch, tokenizer.pad_id, tokenizer.answer_id)
    config = TwinConfig(vocab_size=len(tokenizer), context=x.shape[1] + 1, dropout=0.0)
    model = TwinTransformer(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(300):
        loss = masked_loss(model(x), y, mask)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.05


def test_parse_output():
    assert parse_output(" (4-3)+4/6 ; 1 4/6 <EOS>") == (["(4-3)+4/6", "1 4/6"], "1 4/6")
    assert parse_output(" 1/5 <EOS>") == (["1/5"], "1/5")
    assert parse_output(" (4-3)+4/6 ; 1 4/") [1] is None       # nema <EOS>
    assert parse_output(" <EOS>") == ([], None)                 # prazan izlaz
    assert parse_output(" 1 4/6 ; (4-3 <EOS>")[1] is None       # poslednji segment nije broj
