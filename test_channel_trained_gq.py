"""End-to-end GQ sends four hard symbols during training, with a frozen codebook."""

import math
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

import run_classification as comparison


class ShiftedQAM(comparison.QAM):
    """Move every sent index to its successor on the project's 16-QAM grid."""

    def __init__(self):
        super().__init__(16, 12)
        self.frames = []

    def awgn(self, symbols):
        self.frames.append(symbols.detach().clone())
        sent = self.demodulate(symbols)
        return self.modulate((sent + 1) % 16)


class ChannelTrainedGQTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(107)

    @torch.no_grad()
    def test_both_modes_classify_received_codewords_when_every_index_is_wrong(self):
        model = comparison.build_model("tokencom", 12)
        channel = ShiftedQAM()
        images = torch.randn(2, 3, 32, 32)
        inputs = []
        hook = model.Classifier.register_forward_pre_hook(
            lambda _module, args: inputs.append(args[0].detach().clone()))
        logits = []
        try:
            for train in (True, False):
                model.train(train)
                # Keep feature statistics fixed when comparing the two paths.
                for module in model.modules():
                    if isinstance(module, nn.BatchNorm2d):
                        module.eval()
                result = model(images, channel)
                logits.append(result[0] if train else result)
                self.assertEqual(tuple(channel.frames[-1].shape), (2 * 4, 2))
                sent = channel.demodulate(channel.frames[-1]).reshape(2, 4)
                torch.testing.assert_close(model.last_sent_indices, sent)
                received = (sent + 1) % 16
                torch.testing.assert_close(model.last_received_indices, received)
                exact = model.codebook[received].reshape(2, 4, 4, 128).permute(0, 3, 1, 2)
                torch.testing.assert_close(inputs[-1], exact, rtol=0, atol=0)
        finally:
            hook.remove()
        self.assertEqual(len(channel.frames), 2)
        torch.testing.assert_close(inputs[0], inputs[1], rtol=0, atol=0)
        torch.testing.assert_close(logits[0], logits[1])

    def test_classification_gradient_reaches_sender_and_receiver_with_frozen_codebook(self):
        model = comparison.build_model("tokencom", 12).train()
        images = torch.randn(3, 3, 32, 32)
        labels = torch.tensor([2, 6, 8])
        initial_codebook = model.codebook.clone()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        total, logits, ce, tdc = comparison.forward_loss(
            "tokencom", model, images, labels, comparison.QAM(16, 12), epoch=1)
        torch.testing.assert_close(total, ce + tdc)
        torch.testing.assert_close(ce, F.cross_entropy(logits, labels))
        rate = model.pending_group_kl
        self.assertEqual(tuple(rate.shape), (len(images), 4))
        self.assertEqual(comparison.transmission_metadata(model)["kl_loss_weight"], 1.0)
        torch.testing.assert_close(tdc.detach(), model.tdc(rate))
        self.assertGreater(tdc.item(), 0)
        # Backprop just task CE. KL gradients alone cannot satisfy this test.
        ce.backward()
        for module in (model.Encoder, model.mean_head, model.logvar_head, model.Classifier):
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            self.assertTrue(grads)
            self.assertTrue(all(g.isfinite().all().item() for g in grads))
            self.assertTrue(any(torch.count_nonzero(g).item() > 0 for g in grads))
        self.assertFalse(model.codebook.requires_grad)
        self.assertNotIn("codebook", dict(model.named_parameters()))
        self.assertIsNone(model.codebook.grad)
        optimizer.step()
        self.assertTrue(torch.equal(initial_codebook, model.codebook))
        previous_lambda = model.tdc.lambda_mean.clone()
        model.tdc.update(rate)
        self.assertFalse(torch.equal(previous_lambda, model.tdc.lambda_mean))

    def test_reference_checkpoint_tag_preserves_gaussian_training_path(self):
        old_tag = "tokencom_gq_reference_16x512_v3"
        source = comparison.build_model("tokencom", 12, architecture=old_tag)
        restored = comparison.build_model("tokencom", 12, architecture=old_tag)
        restored.load_state_dict(source.state_dict(), strict=True)
        restored.train()
        # v3 accepted Gaussian training without constructing or invoking QAM.
        with torch.no_grad():
            logits, tdc, costs = restored(torch.randn(2, 3, 32, 32))
        self.assertEqual(tuple(logits.shape), (2, 10))
        self.assertEqual(tuple(costs.shape), (2, 4))
        self.assertTrue(torch.isfinite(tdc).item())

    def test_direct_ste_commitment_uses_sent_word_and_preserves_identity_gradient(self):
        tag = comparison.TOKENCOM_GQ_STE_COMMIT_ARCHITECTURE
        model = comparison.build_model("tokencom", 12, tag).train()
        mean = (torch.randn(2, 128, 4, 4) * .03).requires_grad_()
        logvar = torch.zeros_like(mean, requires_grad=True)
        with patch.object(model, "posterior", return_value=(mean, logvar)):
            logits, extra, kl = model(torch.zeros(2, 3, 32, 32), ShiftedQAM())
        sent = model.codebook[model.last_sent_indices]
        received = model.codebook[model.last_received_indices]
        expected = (model.as_groups(mean) - sent).square().mean()
        wrong_target = (model.as_groups(mean) - received).square().mean()
        torch.testing.assert_close(model.last_commitment_mse, expected.detach())
        self.assertFalse(torch.allclose(expected, wrong_target))
        torch.testing.assert_close(extra, model.kl_weight * model.tdc(kl) + .01 * expected)
        contribution = extra - model.kl_weight * model.tdc(kl)
        observed = torch.autograd.grad(contribution, mean)[0]
        target = model.as_feature_map(sent)
        torch.testing.assert_close(observed, .01 * 2 * (mean - target) / mean.numel(),
                                   rtol=1e-3, atol=1e-7)
        restored = comparison.build_model("tokencom", 12, tag)
        restored.load_state_dict(model.state_dict(), strict=True)
        self.assertEqual(restored.commitment_weight, .01)
        self.assertTrue(restored.direct_ste)
        model.eval()
        baseline = comparison.build_model("tokencom", 12, comparison.TOKENCOM_GQ_DIRECT_STE_ARCHITECTURE).eval()
        baseline.load_state_dict(model.state_dict(), strict=True)
        images = torch.randn(2, 3, 32, 32)
        with torch.no_grad():
            torch.testing.assert_close(model(images, ShiftedQAM()), baseline(images, ShiftedQAM()))
        self.assertNotIn("codebook", dict(model.named_parameters()))

    def test_annealing_schedule_resume_and_hard_forward(self):
        tag = comparison.TOKENCOM_GQ_ANNEAL_ARCHITECTURE
        model = comparison.build_model("tokencom", 12, tag)
        self.assertFalse(model.direct_ste)
        self.assertEqual(model.kl_weight, 0.1)
        for epoch, expected in [(1, 2), (20, 2), (21, 1.9875), (60, 1.5), (100, 1), (200, 1)]:
            model.set_training_epoch(epoch)
            self.assertAlmostEqual(model.softmax_temperature, expected)
        restored = comparison.build_model("tokencom", 12, tag)
        restored.load_state_dict(model.state_dict())
        restored.set_training_epoch(61)
        self.assertAlmostEqual(restored.softmax_temperature, 1.4875)
        model.train()
        mean = (torch.randn(2, 128, 4, 4) * .03).requires_grad_()
        logvar = (torch.randn_like(mean) * .01).requires_grad_()
        direction = torch.randn_like(mean)
        features, gradients = [], []
        for epoch in (1, 100):
            model.set_training_epoch(epoch)
            feature = model._channel_features(mean, logvar, ShiftedQAM())
            features.append(feature.detach())
            gradients.append(torch.autograd.grad((feature * direction).sum(), mean)[0])
        torch.testing.assert_close(features[0], features[1], rtol=0, atol=0)
        self.assertFalse(torch.allclose(gradients[0], gradients[1]))
        self.assertTrue(all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in gradients))

    def test_direct_ste_received_values_and_identity_mean_gradient(self):
        model = comparison.build_model("tokencom", 12, comparison.TOKENCOM_GQ_DIRECT_STE_ARCHITECTURE).train()
        mean = torch.randn(2, 128, 4, 4, requires_grad=True)
        logvar = torch.zeros_like(mean, requires_grad=True)
        features = model._channel_features(mean, logvar, ShiftedQAM())
        expected = model.as_feature_map(model.codebook[model.last_received_indices])
        torch.testing.assert_close(features, expected, rtol=0, atol=0)
        direction = torch.randn_like(features)
        mean_grad, variance_grad = torch.autograd.grad(
            (features * direction).sum(), (mean, logvar), allow_unused=True)
        torch.testing.assert_close(mean_grad, direction, rtol=0, atol=0)
        self.assertIsNone(variance_grad)
        self.assertEqual(model._transition.numel(), 0)

    def test_direct_ste_task_tdc_gradients_and_checkpoint_restoration(self):
        tag = comparison.TOKENCOM_GQ_DIRECT_STE_ARCHITECTURE
        model = comparison.build_model("tokencom", 12, tag).train()
        logits, tdc, rates = model(torch.randn(2, 3, 32, 32), comparison.QAM(16, 12))
        ce = F.cross_entropy(logits, torch.tensor([2, 6]))
        ce.backward(retain_graph=True)
        self.assertIsNone(model.logvar_head.weight.grad)
        self.assertGreater(model.mean_head.weight.grad.abs().sum().item(), 0)
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.Encoder.parameters()))
        model.zero_grad(set_to_none=True)
        tdc.backward()
        # Unit variance is a stationary point of KL and receives no task gradient.
        self.assertEqual(model.logvar_head.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.mean_head.weight.grad.abs().sum().item(), 0)
        model.tdc.update(rates.detach())
        restored = comparison.build_model("tokencom", 12, tag)
        restored.load_state_dict(model.state_dict(), strict=True)
        self.assertTrue(restored.direct_ste)
        self.assertEqual((restored.kl_weight, restored.prior_beta, restored.tdc.target_bits), (0.1, 1.0, 4))
        self.assertEqual(comparison.transmission_metadata(restored)["softmax_temperature"], None)
        torch.testing.assert_close(restored.tdc.lambda_mean, model.tdc.lambda_mean)
        self.assertFalse(model.codebook.requires_grad)

    def test_sender_gradient_matches_soft_expected_received_codeword(self):
        # Isolate the straight-through estimator from classification and TDC.
        model = comparison.build_model("tokencom", 12).train()
        self.assertEqual(comparison.transmission_metadata(model)["softmax_temperature"], 1.0)
        channel = comparison.QAM(16, 12)
        # Moderate posterior scores keep the soft probability gradients measurable.
        mean = (torch.randn(1, 128, 4, 4) * .03).requires_grad_()
        logvar = (torch.randn_like(mean) * .01).requires_grad_()
        with patch.object(model, "posterior", return_value=(mean, logvar)):
            features = model.received_features(torch.zeros(1, 3, 32, 32), channel)
        direction = torch.randn_like(features)
        observed = torch.autograd.grad((features * direction).sum(), (mean, logvar))

        # Integrate independent I/Q Gaussian noise over the four slicer bins.
        sigma = float(channel.delta)
        cdf = lambda x: 0.5 * (1 + math.erf(x / (sigma * math.sqrt(2))))
        edges = [-math.inf, 0.5, 1.5, 2.5, math.inf]
        axis = torch.tensor([[cdf(right-k) - cdf(left-k) for left, right in zip(edges, edges[1:])]
                             for k in range(4)])
        transition = torch.kron(axis, axis)
        mu = mean.permute(0, 2, 3, 1).reshape(1, 4, 512)
        std = (0.5 * logvar).exp().permute(0, 2, 3, 1).reshape_as(mu)
        normal = torch.distributions.Normal
        words = model.codebook
        scores = (normal(mu.unsqueeze(2), std.unsqueeze(2)).log_prob(words)
                  - normal(0., 1.).log_prob(words)).sum(-1)
        soft = (scores.softmax(-1) @ transition @ words).view(1, 4, 4, 128).permute(0, 3, 1, 2)
        expected = torch.autograd.grad((soft * direction).sum(), (mean, logvar))
        for actual, reference in zip(observed, expected):
            self.assertGreater(reference.norm().item(), 0)
            self.assertLess((actual-reference).norm().item() / reference.norm().item(), 2e-4)

    @torch.no_grad()
    def test_legacy_channel_checkpoints_keep_their_loss_and_temperature(self):
        legacy = comparison.build_model("tokencom", 12, "tokencom_gq_channel_16x512_v4").eval()
        t2 = comparison.build_model("tokencom", 12, "tokencom_gq_channel_16x512_t2_v5").eval()
        small = comparison.build_model("tokencom", 12, "tokencom_gq_channel_16x512_t1_kl001_v6").eval()
        current = comparison.build_model("tokencom", 12, comparison.TOKENCOM_GQ_ARCHITECTURE).eval()
        current.load_state_dict(legacy.state_dict(), strict=True)
        self.assertEqual((legacy.softmax_temperature, legacy.kl_weight), (1.0, 0.1))
        self.assertEqual((t2.softmax_temperature, t2.kl_weight), (2.0, 0.1))
        self.assertEqual((small.softmax_temperature, small.kl_weight), (1.0, 0.01))
        self.assertEqual((current.softmax_temperature, current.kl_weight), (1.0, 1.0))
        images = torch.randn(2, 3, 32, 32)
        channel = ShiftedQAM()
        torch.testing.assert_close(legacy(images, channel), current(images, channel), rtol=0, atol=0)
        self.assertTrue(torch.equal(legacy.last_sent_indices, current.last_sent_indices))


if __name__ == "__main__":
    unittest.main()
