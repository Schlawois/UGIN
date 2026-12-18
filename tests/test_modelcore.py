import argparse
import importlib.util
import json
import tempfile
import threading
import unittest
from dataclasses import asdict
from pathlib import Path

TORCH = importlib.util.find_spec("torch") is not None
if TORCH:
    import torch
    from ugin.modelcore import Model, ModelConfig
    from ugin.modeldata import Dataset, file_digest, prepare, split_for
    from ugin.modelnet import Client, Queue, make_server, work_once
    from ugin.modeltrain import batch, evaluate, load_checkpoint, loss_sum, train


@unittest.skipUnless(TORCH, "Optional model training dependency is not installed")
class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(13)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = ModelConfig(
            width=16, layers=1, heads=2, context=96, checkpoint_blocks=False
        )
        self.config_path = self.root / "config.json"
        self.config_path.write_text(json.dumps(asdict(self.config)))
        self.source = self.root / "data.jsonl"
        self.rows = [
            dict(
                domain="Mathematik",
                question=f"{n}+1?",
                answer=str(n + 1),
                family=f"test-{n}",
                provenance="synthetic test",
                license="local test",
            )
            for n in range(30)
        ]
        self.source.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
        self.data = self.root / "data.sqlite"
        prepare(self.source, self.data, 96)

    def tearDown(self):
        self.temp.cleanup()

    def args(self, name, steps, resume=None, **changes):
        values = dict(
            data=str(self.data),
            config=str(self.config_path),
            output=str(self.root / name),
            device="cpu",
            precision="float32",
            steps=steps,
            batch=2,
            accumulate=2,
            lr=0.001,
            warmup=2,
            seed=13,
            eval_every=2,
            eval_limit=4,
            resume=resume,
            initialize=None,
        )
        return argparse.Namespace(**(values | changes))

    def test_parameter_count_causality_and_gradients(self):
        model = Model(self.config)
        self.assertEqual(
            sum(p.numel() for p in model.parameters()), self.config.parameters()
        )
        x = torch.tensor([[256, 65, 66, 67]])
        before = model(x)
        x = x.clone()
        x[0, 3] = 90
        torch.testing.assert_close(before[:, :3], model(x)[:, :3])
        before.sum().backward()
        self.assertTrue(
            all(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in model.parameters()
            )
        )
        with self.assertRaises(ValueError):
            ModelConfig(width=15, heads=2).validate()

    def test_mask_split_and_nontruncation(self):
        data = Dataset(self.data, "train", 96)
        try:
            x, y, row = data[0]
            self.assertEqual(
                y[: len(row["prefix"]) - 1], [-100] * (len(row["prefix"]) - 1)
            )
            self.assertEqual(
                y[len(row["prefix"]) - 1 :], list(row["answer"].encode()) + [257]
            )
            self.assertEqual(split_for(row["family"]), "train")
            self.assertEqual(len(x), len(y))
        finally:
            data.close()
        with self.assertRaises(ValueError):
            prepare(self.source, self.root / "short.sqlite", 4)
        self.assertFalse((self.root / "short.sqlite").exists())

    def test_cross_split_duplicate_rejected(self):
        self.rows.append(self.rows[0] | {"family": "other-family"})
        self.source.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
        with self.assertRaises(ValueError):
            prepare(self.source, self.root / "bad.sqlite", 96)

    def test_plain_text_pretraining_targets_every_byte(self):
        for row in self.rows:
            row["question"] = ""
            row["answer"] = "Text number " + row["answer"]
        self.source.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
        target = self.root / "plain.sqlite"
        prepare(self.source, target, 96)
        data = Dataset(target, "train", 96)
        try:
            x, labels, row = data[0]
            self.assertEqual(x[0], 256)
            self.assertNotIn(-100, labels)
            self.assertEqual(labels, list(row["answer"].encode()) + [257])
        finally:
            data.close()

    def test_https_and_bad_uploads(self):
        import ssl
        import subprocess

        cert, key = self.root / "cert.pem", self.root / "key.pem"
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-keyout",
                str(key),
                "-out",
                str(cert),
                "-days",
                "1",
                "-subj",
                "/CN=localhost",
                "-addext",
                "subjectAltName=DNS:localhost,IP:127.0.0.1",
            ],
            check=True,
            capture_output=True,
        )
        queue = Queue(self.root / "main")
        credentials = self.root / "worker.json"
        queue.add_worker("one", credentials)
        job = queue.submit(self.data, asdict(self.config), 1)
        server = make_server(queue, "127.0.0.1", 0, str(cert), str(key), max_result=8)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"https://localhost:{server.server_port}"
            creds = json.loads(credentials.read_text())
            with self.assertRaises(ssl.SSLError):
                Client(url, creds).request("/claim")
            client = Client(url, creds, str(cert))
            spec = client.request("/claim")
            self.assertEqual(spec["id"], job)
            with self.assertRaises(PermissionError):
                client.request(f"/jobs/{job}/renew", lease="wrong")
            payload = self.root / "oversized.pt"
            payload.write_bytes(b"123456789")
            with self.assertRaises(PermissionError):
                client.request(
                    f"/jobs/{job}/result", lease=spec["lease"], upload=payload
                )
            self.assertEqual(list((queue.root / "results").iterdir()), [])
            client.request(f"/jobs/{job}/fail", lease=spec["lease"])
            with self.assertRaises(PermissionError):
                client.request(f"/jobs/{job}/renew", lease=spec["lease"])
            (queue.root / "credentials/one.json").unlink()
            with self.assertRaises(PermissionError):
                client.request("/claim")
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_growth_preserves_logits_and_parameters(self):
        model = Model(self.config).eval()
        x = torch.tensor([[256, 65, 66]])
        grown = model.grown(layers=2, context=192).eval()
        torch.testing.assert_close(model(x), grown(x), rtol=0, atol=0)
        self.assertEqual(
            sum(p.numel() for p in grown.parameters()), grown.config.parameters()
        )
        with self.assertRaises(ValueError):
            model.grown(context=32)
        with self.assertRaises(ValueError):
            model.grown(layers=-1)

    def test_checkpoint_blocks_match_gradients(self):
        ordinary = Model(self.config)
        checked = Model(
            ModelConfig(**(asdict(self.config) | {"checkpoint_blocks": True}))
        )
        checked.load_state_dict(ordinary.state_dict())
        x = torch.tensor([[256, 65, 66]])
        ordinary(x).sum().backward()
        checked(x).sum().backward()
        for a, b in zip(ordinary.parameters(), checked.parameters()):
            torch.testing.assert_close(a.grad, b.grad)

    def test_accumulation_matches_full_batch(self):
        first, second = Model(self.config), Model(self.config)
        second.load_state_dict(first.state_dict())
        data = Dataset(self.data, "train", 96)
        try:
            x, y = batch(data, [0, 1, 2], torch.device("cpu"))
            loss, count = loss_sum(first, x, y)
            (loss / count).backward()
            for index in [0, 1, 2]:
                x, y = batch(data, [index], torch.device("cpu"))
                loss, _ = loss_sum(second, x, y)
                (loss / count).backward()
            for a, b in zip(first.parameters(), second.parameters()):
                torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-4)
        finally:
            data.close()

    def test_exact_resume_and_changed_data_rejected(self):
        train(self.args("full", 4))
        train(self.args("part", 2))
        checkpoint = str(self.root / "part/step-000000002.pt")
        train(self.args("resumed", 4, checkpoint))
        full, fs = load_checkpoint(
            self.root / "full/step-000000004.pt", torch.device("cpu")
        )
        resumed, rs = load_checkpoint(
            self.root / "resumed/step-000000004.pt", torch.device("cpu")
        )
        for a, b in zip(full.parameters(), resumed.parameters()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        torch.testing.assert_close(fs["sampler_rng"], rs["sampler_rng"])
        self.rows[0]["answer"] = "different"
        self.source.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
        changed = self.root / "changed.sqlite"
        prepare(self.source, changed, 96)
        with self.assertRaises(ValueError):
            train(self.args("reject", 5, checkpoint, data=str(changed)))

    def test_bundle_warmstart_preserves_ancestral_history(self):
        from ugin.modelbundle import export_bundle, load_bundle, validate_history

        train(self.args("ancestor", 1))
        checkpoint = self.root / "ancestor/step-000000001.pt"
        model, _ = load_checkpoint(checkpoint, torch.device("cpu"))
        original_sha = file_digest(self.data)
        self.assertEqual(model.training_history, [original_sha])
        self.assertTrue(model.history_complete)
        bundle = self.root / "ancestor.npz"
        export_bundle(model.grown(), bundle, file_digest(checkpoint))
        restored, _ = load_bundle(bundle)
        for a, b in zip(model.parameters(), restored.parameters()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        self.rows[0]["answer"] = "changed"
        self.source.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
        changed = self.root / "changed.sqlite"
        prepare(self.source, changed, 96)
        train(
            self.args("descendant", 1, data=str(changed), initialize_bundle=str(bundle))
        )
        descendant, _ = load_checkpoint(
            self.root / "descendant/step-000000001.pt", torch.device("cpu")
        )
        self.assertEqual(
            descendant.training_history, [original_sha, file_digest(changed)]
        )
        self.assertTrue(descendant.history_complete)
        with self.assertRaises(ValueError):
            validate_history([original_sha, original_sha], True)
        with self.assertRaises(ValueError):
            validate_history(["not a digest"], True)

    def test_every_area_weighs_by_its_rows_whatever_its_answer_length(self):
        from ugin.modeltrain import area_loss, area_weights

        plans = [dict(self.rows[0], domain="Planung", question=f"Plan {n}?",
                      answer=f"Mathematik: Was ist {n}+1?", family=f"plan-{n}") for n in range(30)]
        source = self.root / "areas.jsonl"
        source.write_text("".join(json.dumps(row) + "\n" for row in self.rows + plans))
        prepare(source, self.root / "areas.sqlite", 96)
        model = Model(self.config)
        data = Dataset(self.root / "areas.sqlite", "train", 96)
        try:
            weight_of = area_weights(data)
            totals: dict = {}
            for index in range(len(data)):
                _, labels, row = data[index]
                rows, weight = totals.get(row["domain"], (0, 0.0))
                count = sum(t != -100 for t in labels)
                totals[row["domain"]] = (rows + 1, weight + weight_of[index] * count)
            self.assertGreater(len(totals), 1)
            for rows, weight in totals.values():  # an area weighs as much as it has rows
                self.assertAlmostEqual(weight, rows, places=6)
            x, y = batch(data, [0, 1, 2], torch.device("cpu"))
            value, tokens = area_loss(model, x, y, torch.tensor([weight_of[i] for i in range(3)]))
            rows = [loss_sum(model, x[i : i + 1], y[i : i + 1]) for i in range(3)]
            self.assertAlmostEqual(float(value), sum(float(s) * weight_of[i]
                                                     for i, (s, _) in enumerate(rows)), places=4)
            self.assertAlmostEqual(float(tokens), sum(float(s) for s, _ in rows), places=3)
        finally:
            data.close()

    def test_real_learning_and_failure_report(self):
        model = Model(self.config)
        data = Dataset(self.data, "train", 96)
        try:
            x, y = batch(data, [0, 1], torch.device("cpu"))
            before = float(loss_sum(model, x, y)[0].detach())
            opt = torch.optim.AdamW(model.parameters(), lr=0.01)
            for _ in range(30):
                opt.zero_grad()
                value, count = loss_sum(model, x, y)
                (value / count).backward()
                opt.step()
            self.assertLess(float(loss_sum(model, x, y)[0].detach()), before * 0.5)
            report = evaluate(model, data, limit=4, exact=True)
            self.assertEqual(report["examples"], 4)
            self.assertEqual(len(report["failures"]), 4 - report["exact"])
        finally:
            data.close()

    def test_network_auth_lease_and_actual_worker(self):
        queue = Queue(self.root / "main")
        credentials = self.root / "worker.json"
        queue.add_worker("one", credentials)
        from ugin.modelbundle import export_bundle

        initial = Model(self.config)
        initial.training_history = ["b" * 64]
        initial.history_complete = True
        bundle = self.root / "initial.npz"
        export_bundle(initial, bundle, "a" * 64)
        job = queue.submit(self.data, asdict(self.config), 1, initialize_bundle=bundle)
        server = make_server(queue, "127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            wrong = Client(url, {"worker": "one", "token": "wrong"})
            with self.assertRaises(PermissionError):
                wrong.request("/claim")
            client = Client(url, json.loads(credentials.read_text()))
            report = work_once(self.root / "remote", client, max_steps=2)
            self.assertEqual(report["status"], "quarantined_not_promoted")
            with queue.connect() as db:
                state, result = db.execute(
                    "SELECT state,result FROM jobs WHERE id=?", (job,)
                ).fetchone()
            self.assertEqual(state, "completed")
            model, _ = load_checkpoint(
                queue.root / "results" / result, torch.device("cpu")
            )
            self.assertEqual(model.config, self.config)
            self.assertEqual(model.training_history, ["b" * 64, file_digest(self.data)])
            self.assertTrue(model.history_complete)
            train(
                self.args(
                    "local-equivalent",
                    1,
                    initialize_bundle=str(bundle),
                    batch=1,
                    accumulate=1,
                    lr=0.0003,
                    warmup=100,
                    seed=271,
                    eval_every=100,
                    eval_limit=128,
                )
            )
            local, _ = load_checkpoint(
                self.root / "local-equivalent/step-000000001.pt", torch.device("cpu")
            )
            for a, b in zip(model.parameters(), local.parameters()):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            self.assertIsNone(client.request("/claim"))
            self.assertFalse((self.root / "main/state/text-checkpoints").exists())
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_expired_lease_cancel_and_tls_requirement(self):
        queue = Queue(self.root / "main")
        job = queue.submit(self.data, asdict(self.config), 1)
        first = queue.claim("one")
        with queue.connect() as db:
            db.execute("UPDATE jobs SET deadline=0 WHERE id=?", (job,))
        second = queue.claim("two")
        self.assertNotEqual(first["lease"], second["lease"])
        with self.assertRaises(PermissionError):
            queue.renew(job, "one", first["lease"])
        with queue.connect() as db:
            db.execute("UPDATE jobs SET state='cancelled' WHERE id=?", (job,))
        with self.assertRaises(PermissionError):
            queue.complete(job, "two", second["lease"], "bad.pt")
        with self.assertRaises(ValueError):
            make_server(queue, "0.0.0.0", 0)
        with self.assertRaises(ValueError):
            Client("http://example.com", {})

    def test_portable_queue_survives_move(self):
        import shutil

        queue = Queue(self.root / "main")
        job = queue.submit(self.data, asdict(self.config), 1)
        shutil.copytree(self.root / "main", self.root / "replacement")
        moved = Queue(self.root / "replacement")
        claimed = moved.claim("worker")
        self.assertEqual(claimed["id"], job)
        self.assertEqual(
            file_digest(moved.root / "datasets" / f"{claimed['data_sha256']}.sqlite"),
            claimed["data_sha256"],
        )


if __name__ == "__main__":
    unittest.main()
