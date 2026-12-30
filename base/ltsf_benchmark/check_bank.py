"""Small independent full-bank cross-check on A3. No fits or test queries."""
from engine import OUT, b, settings
from ltsf_benchmark.preflight import ReferenceWindows, head
from RAFT.model import RAFT
from RAFT.upstream.RAFT import Model as Original
from types import SimpleNamespace
import torch


@torch.no_grad()
def check(ds, h):
    d = b.Protocol(ds, h)
    train = d.batches(0, "cpu")
    valid = head(d.batches(1, "cpu"), 12)
    idx = torch.arange(len(valid))
    x, _ = valid.get(idx)
    args = SimpleNamespace(**settings(ds, h, "RAFT")["args"])
    tested = RAFT(args).eval()
    tested.device = torch.device("cpu")
    samples = tested.prepare(train, valid, "valid")
    ref = Original(args).eval()
    ref.device = torch.device("cpu")
    ref.load_state_dict(tested.state_dict())
    ref.rt.prepare_dataset(ReferenceWindows(train))
    reference = ref.rt.retrieve(x[..., 0].contiguous(), idx, train=False)
    ours = tested.retrieval_dict["valid"]
    err = (ours-reference).abs().max().item()
    torch.testing.assert_close(ours, reference, rtol=5e-5, atol=5e-5)
    ref.retrieval_dict = {"valid":reference}
    expected = ref(x[..., 0], idx, "valid")
    actual = tested(samples.get(idx)[0])
    torch.testing.assert_close(expected, actual, rtol=5e-5, atol=5e-5)
    return dict(dataset=ds, H=h, candidates=len(train), validation_queries=len(valid),
                retrieved_max_z_error=err, forecast_max_z_error=(actual-expected).abs().max().item(),
                status="pass")


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(b.SEED)
    records = []
    for ds in ("PEMS08","PEMS04"):
        for h in (96,24,48):
            b.check()
            row = check(ds,h)
            b.log("CHECK FULL TRAINING BANK",row)
            records.append(row)
            b.csv_out(OUT/"results/full_bank_check.csv",records)
