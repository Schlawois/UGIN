"""Speed items R3 (RoPE tables computed once), R6 (generate with a key/value
cache) and R15 (a verbund chain looks up each model's context once): the
results stay those of the old code, which is copied here as the reference."""

import importlib.util
import random
import unittest
from types import SimpleNamespace
from unittest import mock

TORCH = importlib.util.find_spec("torch") is not None
if TORCH:
    import torch

    from ugin import modelcore
    from ugin.modelcore import BOS, EOS, PAD, VOCAB, Model, ModelConfig


def old_rotate(x):
    """modelcore.rotate before R3."""
    length, width = x.shape[-2:]
    frequency = 1.0 / (
        10000 ** (torch.arange(0, width, 2, device=x.device).float() / width)
    )
    angles = torch.arange(length, device=x.device).float()[:, None] * frequency[None, :]
    a, b = x[..., ::2].float(), x[..., 1::2].float()
    return (
        torch.stack(
            (a * angles.cos() - b * angles.sin(), a * angles.sin() + b * angles.cos()),
            dim=-1,
        )
        .flatten(-2)
        .to(x.dtype)
    )


def old_generate(self, tokens, max_new=128):
    """Model.generate before R6 (a full forward per token), with the old rotate."""
    with mock.patch.object(modelcore, "rotate", old_rotate), torch.no_grad():
        if type(max_new) is not int or max_new < 0:
            raise ValueError("Invalid generation length")
        self.eval()
        values = list(tokens)
        if not values or len(values) > self.config.context:
            raise ValueError("Prompt outside context")
        # No silent left truncation: a longer context requires an explicit config.
        for _ in range(min(max_new, self.config.context - len(values) + 1)):
            logits = self(torch.tensor([values], device=self.embedding.weight.device))[
                0, -1
            ].float()
            logits[BOS], logits[PAD] = -torch.inf, -torch.inf
            token = int(logits.argmax())
            values.append(token)
            if token == EOS:
                break
        return values[len(tokens) :]


def devices():
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def random_model(context=48, device="cpu", seed=5):
    """A random model whose greedy output varies, often wants BOS or PAD
    (so the masking matters) and sometimes ends with EOS."""
    torch.manual_seed(seed)
    model = Model(ModelConfig(width=32, layers=2, heads=4, context=context,
                              expansion=2, checkpoint_blocks=False))
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.ndim == 2:
                parameter.normal_(0, 0.2)
        model.embedding.weight[[BOS, PAD]] *= 3
        model.embedding.weight[EOS] *= 2
    return model.to(device)


@unittest.skipUnless(TORCH, "Optional model training dependency is not installed")
class RopeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_rotate_is_bitwise_the_old_formula_with_the_same_gradient(self):
        torch.manual_seed(1)
        for device in devices():
            for dtype in (torch.float32, torch.float64, torch.bfloat16):
                for width in (2, 8, 16, 48):
                    for length in (1, 2, 7, 64, 255, 256, 300):
                        x = torch.randn(2, 3, length, width, device=device).to(dtype)
                        old_x = x.clone().requires_grad_()
                        new_x = x.clone().requires_grad_()
                        old = old_rotate(old_x)
                        new = modelcore.rotate(new_x)
                        self.assertTrue(torch.equal(old, new), (device, dtype, width, length))
                        self.assertTrue(torch.equal(modelcore.rotate(x), old))  # cached
                        weights = torch.randn_like(old)
                        (old * weights).sum().backward()
                        (new * weights).sum().backward()
                        self.assertTrue(torch.equal(old_x.grad, new_x.grad))

    def test_rows_of_a_table_do_not_depend_on_its_length(self):
        # generate rotates with rows of the one context-long table (R6).
        for device in devices():
            for width in (8, 16, 48):
                cos, sin = modelcore.rope(256, width, device)
                for length in range(1, 257):
                    short = modelcore.rope(length, width, device)
                    self.assertTrue(torch.equal(short[0], cos[:length]))
                    self.assertTrue(torch.equal(short[1], sin[:length]))

    def test_training_forward_and_backward_are_bitwise_unchanged(self):
        for checkpointed in (False, True):
            torch.manual_seed(3)
            model = Model(ModelConfig(width=32, layers=2, heads=4, context=40,
                                      checkpoint_blocks=checkpointed)).train()
            tokens = torch.randint(0, VOCAB, (3, 40))
            results = []
            for rotate in (old_rotate, modelcore.rotate):
                model.zero_grad()
                with mock.patch.object(modelcore, "rotate", rotate):
                    logits = model(tokens)
                    loss = torch.nn.functional.cross_entropy(
                        logits[:, :-1].reshape(-1, VOCAB), tokens[:, 1:].reshape(-1))
                    loss.backward()
                results.append([logits.detach()] + [p.grad.clone() for p in model.parameters()])
            for old, new in zip(*results):
                self.assertTrue(torch.equal(old, new))

    def test_training_after_generating_under_inference_mode(self):
        for device in devices():
            modelcore._ROPE.clear()
            torch.manual_seed(4)
            model = Model(ModelConfig(width=32, layers=2, heads=4, context=40,
                                      checkpoint_blocks=True)).to(device)
            with torch.inference_mode():
                model.generate([BOS, 65, 66], 5)  # the context-long table
                model(torch.tensor([[BOS] * 17], device=device))  # a 17-long table
            self.assertTrue(modelcore._ROPE)
            self.assertFalse(any(t.is_inference() for pair in modelcore._ROPE.values() for t in pair))
            model.train()
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            before = model.blocks[0].qkv.weight.detach().clone()
            for length in (40, 17):
                tokens = torch.randint(0, 256, (2, length), device=device)
                logits = model(tokens)
                torch.nn.functional.cross_entropy(
                    logits[:, :-1].reshape(-1, VOCAB), tokens[:, 1:].reshape(-1)).backward()
                optimizer.step()
                optimizer.zero_grad()
            self.assertFalse(torch.equal(before, model.blocks[0].qkv.weight.detach()))


@unittest.skipUnless(TORCH, "Optional model training dependency is not installed")
class GenerateTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def compare(self, model, count, seed):
        """``count`` random prompts up to the context (1, 2, context-1 and
        context among them): the new generate gives the old loop's tokens."""
        context = model.config.context
        rng = random.Random(seed)
        ended = full = masked = 0
        for case in range(count):
            length = [1, 2, context - 1, context][case] if case < 4 else rng.randint(1, context)
            tokens = [rng.randrange(VOCAB) for _ in range(length)]
            max_new = rng.choice([rng.randint(0, context + 2), 128])
            old = old_generate(model, tokens, max_new)
            new = model.generate(tokens, max_new)
            self.assertEqual(new, old, (case, length, max_new))
            bound = min(max_new, context - length + 1)
            self.assertEqual(len(new), bound if not new or new[-1] != EOS else len(new))
            self.assertLessEqual(len(new), bound)
            self.assertNotIn(BOS, new)
            self.assertNotIn(PAD, new)
            self.assertNotIn(EOS, new[:-1])
            ended += bool(new) and new[-1] == EOS
            full += len(new) == bound
            with torch.no_grad():
                device = model.embedding.weight.device
                masked += int(model(torch.tensor([tokens], device=device))[0, -1].argmax()) in (BOS, PAD)
        return ended, full, masked

    def test_200_random_prompts_give_the_old_tokens_on_cpu(self):
        model = random_model()
        model.train()
        ended, full, masked = self.compare(model, 200, seed=3)
        self.assertFalse(model.training)
        # The cases cover the EOS stop, the loop bound and the BOS/PAD mask.
        self.assertGreater(ended, 20)
        self.assertGreater(full, 50)
        self.assertGreater(masked, 20)

    def test_a_deeper_model_and_a_short_context(self):
        torch.manual_seed(8)
        model = Model(ModelConfig(width=24, layers=3, heads=2, context=2,
                                  checkpoint_blocks=True))
        self.compare(model, 20, seed=4)
        self.compare(random_model(context=16, seed=9), 40, seed=5)

    @unittest.skipUnless(TORCH and torch.cuda.is_available(), "No CUDA device")
    def test_random_prompts_give_the_old_tokens_on_cuda(self):
        self.compare(random_model(device="cuda"), 60, seed=6)

    def test_invalid_requests_fail_as_before(self):
        model = random_model(context=8)
        cases = [([65], -1), ([65], 1.0), ([65], True), ([65], "3"), ([65], None),
                 ([], 3), ([65] * 9, 3), ((), 0), ([65] * 9, 0)]
        for tokens, max_new in cases:
            with self.assertRaises(ValueError) as old:
                old_generate(model, tokens, max_new)
            with self.assertRaises(ValueError) as new:
                model.generate(tokens, max_new)
            self.assertEqual(str(new.exception), str(old.exception))
        for tokens in ([65, VOCAB], [-1, 65]):  # an id outside the vocabulary
            with self.assertRaises(IndexError):
                old_generate(model, tokens, 2)
            with self.assertRaises(IndexError):
                model.generate(tokens, 2)
        self.assertEqual(model.generate((65, 66), 0), [])
        self.assertEqual(model.generate((65, 66), 3), old_generate(model, (65, 66), 3))


def old_verbund(self, task, forced=True):
    """Chat.verbund before R15 (a descriptor lookup on every step)."""
    from ugin.chat import Denied
    from ugin.modelcontext import conversation_prompt
    from ugin.verbund import run

    runtime = self.model_runtime
    if runtime is None or not runtime.configured:
        raise Denied("Verbundaufgaben brauchen ein übernommenes Modell (./train.sh chat).")

    def ask(domain, question):
        active, _ = runtime.descriptor(domain)
        asked = conversation_prompt(question, domain, [], active["config"]["context"])
        return runtime.generate(asked, max_new=96, domain=domain)[0]

    steps, result = run(task, ask)
    if result is None and not forced:
        return None
    lines = [f"{index}. Kern → {subject}: {question} → {answer}"
             for index, (subject, question, answer) in enumerate(steps, 1) if answer is not None]
    if result is None:
        planned = steps[-1][1] if steps and steps[-1][2] is None else "(nichts)"
        lines.append(f"Der Kern konnte den nächsten Schritt nicht planen: {planned}")
    else:
        lines.append(f"Ergebnis des Kerns: {result}")
    return ("Verbundaufgabe: Der Kern plant jeden Schritt, das Modell des Fachs antwortet, "
            "die Antwort geht zurück an den Kern.\n" + "\n".join(lines))


class Runtime:
    """Like ModelRuntime: generate verifies the model twice (before and after)."""

    configured = True

    def __init__(self, answer, context=256, fail_at=None, shrink_at=None):
        self.answer, self.context, self.fail_at = answer, context, fail_at
        self.shrink_at = shrink_at
        self.lookups, self.prompts = [], []

    def descriptor(self, domain=None):
        self.lookups.append(domain)
        return {"config": {"context": self.context}}, None

    def generate(self, prompt, max_new=160, domain=None):
        from ugin.chat import Denied

        self.descriptor(domain)
        if len(prompt.encode()) + 1 > self.context:
            raise Denied("Die Frage überschreitet den Kontext des aktiven Modells.")
        self.prompts.append((prompt, max_new, domain))
        if len(self.prompts) == self.fail_at:
            raise Denied("Modell während der Antwort geändert; erneut anfragen.")
        self.descriptor(domain)
        if len(self.prompts) == self.shrink_at:  # a smaller model is activated
            self.context = 40
        question = prompt.rsplit(f"[{domain}] ", 1)[1].rsplit("\nUGIN:", 1)[0]
        return self.answer(domain, question), None


class VerbundContextTests(unittest.TestCase):
    def setUp(self):
        from ugin import verbund
        from ugin.studydata import curriculum_chains

        self.chains = curriculum_chains()
        known = {}
        for _, task, steps in self.chains:
            known.update((("Planung", q), a) for q, a in verbund.planning_rows(task, steps))
            known.update(((subject, q), a) for subject, q, a in steps)
        self.perfect = lambda domain, question: known.get((domain, question), "")

    def run_both(self, task, answer, forced=True, **options):
        from ugin.chat import Chat, Denied

        results = []
        for function in (old_verbund, Chat.verbund):
            runtime = Runtime(answer, **options)
            try:
                result = function(SimpleNamespace(model_runtime=runtime), task, forced)
            except Denied as exc:
                result = ("Denied", str(exc))
            results.append((result, runtime))
        (old, old_runtime), (new, new_runtime) = results
        self.assertEqual(new, old)
        self.assertEqual(new_runtime.prompts, old_runtime.prompts)
        return old_runtime, new_runtime

    def test_same_chains_with_one_context_lookup_per_domain(self):
        from ugin.verbund import planning_rows

        by_length = {}
        for _, task, steps in self.chains:
            by_length.setdefault(len(steps), (task, steps))
        for task, steps in by_length.values():
            old, new = self.run_both(task, self.perfect)
            asks = len(old.prompts)
            self.assertEqual(asks, len(planning_rows(task, steps)) + len(steps))
            self.assertEqual(len(old.lookups), 3 * asks)
            self.assertEqual(len(new.lookups), 2 * asks + len({d for _, _, d in new.prompts}))
            self.assertEqual(len(set(new.lookups) - set(old.lookups)), 0)

    def test_failed_plans_and_denials_stay_the_same(self):
        task, steps = next((t, s) for _, t, s in self.chains if len(s) == 4)
        lost = lambda domain, question: "Kochen: Suppe" if domain == "Planung" else ""  # noqa: E731
        self.run_both(task, lost)
        self.run_both(task, lost, forced=False)
        for fail_at in (1, 2, 5):  # an activation change during a step
            self.run_both(task, self.perfect, fail_at=fail_at)
        self.run_both(task, self.perfect, context=40)  # the prompt exceeds the context

    def test_a_smaller_context_activated_mid_chain_is_still_refused(self):
        from ugin.chat import Chat, Denied

        task = next(t for _, t, s in self.chains if len(s) == 4)
        for function in (old_verbund, Chat.verbund):
            # After two answers the core's model (asked third, its context
            # already looked up) no longer fits the prompt: generate refuses.
            runtime = Runtime(self.perfect, shrink_at=2)
            with self.assertRaises(Denied):
                function(SimpleNamespace(model_runtime=runtime), task)
            self.assertEqual(len(runtime.prompts), 2)
            self.assertEqual(runtime.context, 40)


if __name__ == "__main__":
    unittest.main()
