"""CPU regression checks for masked gradient accumulation and resuming mid-epoch."""

from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import torch

import av2_lora as fit


class AccumulatedTraining(unittest.TestCase):
    def test_static_masks_normalize_each_draw(self):
        value = torch.tensor(2., requires_grad=True)
        examples = {"a": (torch.tensor([0., 0.]), torch.tensor([1., 1.])),
                    "b": (torch.tensor([3., 90.]), torch.tensor([1., 0.]))}

        def flow(model, text, example, generator):
            target, mask = example
            return ((model - target).square() * mask).sum(), mask.sum()

        with patch.object(fit, "flow_error", flow):
            loss = fit.backward_clips(value, None, examples, ["a", "b"], None)
        self.assertEqual(loss.item(), 2.5)
        self.assertEqual(value.grad.item(), 1.)

    def test_shuffled_accumulation_resume(self):
        seed, accum = 2026, 4
        examples = {str(i): torch.tensor(float(i)) for i in range(9)}
        key = "test.lora_B.default.weight"

        def flow(model, text, example, generator):
            target = example + torch.rand((), generator=generator)
            return (model - target).square(), 1.

        def trajectory(first, last, source=None, save=None):
            p = torch.nn.Parameter(torch.tensor(.25))
            optimizer = torch.optim.AdamW([p], lr=.01)
            generator = torch.Generator().manual_seed(seed)
            rng = random.Random(seed)
            identity = {"sampling": "shuffled-epochs", "grad_accum": accum}
            if source:
                state = fit.load(source)
                self.assertEqual((state["identity"], state["step"]), (identity, first))
                with torch.no_grad():
                    p.copy_(state["lora"][key])
                optimizer.load_state_dict(state["optimizer"])
                generator.set_state(state["generator"])
                rng.setstate(state["rng"])
            stream = fit.training_clips(sorted(examples), "shuffled-epochs", seed, rng, first*accum, last*accum)
            presented = []
            with patch.object(fit, "flow_error", flow):
                for step in range(first + 1, last + 1):
                    clips = [next(stream)[1] for _ in range(accum)]
                    presented.extend(clips)
                    optimizer.zero_grad(set_to_none=True)
                    fit.backward_clips(p, None, examples, clips, generator)
                    optimizer.step()
                    if save and step == last:
                        fit.ref.save_checkpoint(save, {key: p}, optimizer, step, identity, rng, generator)
            return presented, p.detach(), optimizer.state[p]["exp_avg"].clone()

        all_names, full_weight, full_adam = trajectory(0, 6)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "checkpoint.pt"
            prefix = trajectory(0, 3, save=ckpt)[0]
            suffix, resumed_weight, resumed_adam = trajectory(3, 6, source=ckpt)
        self.assertEqual(prefix + suffix, all_names)
        for i in (0, 9):
            self.assertEqual(set(all_names[i:i + 9]), set(examples))
        self.assertTrue(torch.equal(full_weight, resumed_weight))
        self.assertTrue(torch.equal(full_adam, resumed_adam))


if __name__ == "__main__":
    unittest.main()
