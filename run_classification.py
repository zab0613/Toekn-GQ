"""Train TokenCom-GQ on CIFAR-10. The default is direct STE with commitment."""

import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from modulation import QAM
from gq_tokencom import ChannelTrainedGaussianQuantTokenCom, GaussianQuantTokenCom, LegacyGaussianQuantTokenCom


TOKENCOM = Path(__file__).resolve().parent
TOKENCOM_GQ_ARCHITECTURE = "tokencom_gq_channel_16x512_t1_kl1_v7"
TOKENCOM_GQ_DIRECT_STE_ARCHITECTURE = "tokencom_gq_channel_16x512_direct_ste_kl01_v1"
TOKENCOM_GQ_STE_COMMIT_ARCHITECTURE = "tokencom_gq_channel_16x512_direct_ste_kl01_commit001_v1"
TOKENCOM_GQ_ANNEAL_ARCHITECTURE = "tokencom_gq_channel_16x512_anneal2to1_kl01_v1"
TOKENCOM_GQ_T1_KL02_ARCHITECTURE = "tokencom_gq_channel_16x512_t1_tdc0p2"
TOKENCOM_GQ_TARGET35_ARCHITECTURE = "tokencom_gq_channel_16x512_t1_kl01_target3p5"
TOKENCOM_GQ_PRIOR2_ARCHITECTURE = "tokencom_gq_channel_16x512_t1_kl01_prior2_v8"
GQ_PRIOR_ARCHITECTURES = {
    0.5: "tokencom_gq_channel_16x512_t1_kl01_prior0p5",
    1.5: "tokencom_gq_channel_16x512_t1_kl01_prior1p5",
    2.0: TOKENCOM_GQ_PRIOR2_ARCHITECTURE,
}
TOKENCOM_GQ_T1_KL001_ARCHITECTURE = "tokencom_gq_channel_16x512_t1_kl001_v6"
TOKENCOM_GQ_T2_ARCHITECTURE = "tokencom_gq_channel_16x512_t2_v5"
TOKENCOM_GQ_T1_ARCHITECTURE = "tokencom_gq_channel_16x512_v4"
GQ_TARGET_ARCHITECTURES = {
    3.5: TOKENCOM_GQ_TARGET35_ARCHITECTURE,
    4.0: TOKENCOM_GQ_T1_ARCHITECTURE,
    4.5: "tokencom_gq_channel_16x512_t1_kl01_target4p5",
}
REFERENCE_GQ_ARCHITECTURE = "tokencom_gq_reference_16x512_v3"
TOKENCOM_GQ_512_OMEGA1_ARCHITECTURE = "tokencom_gaussian_quant_16x512_4tokens_omega1_v2"
TOKENCOM_GQ_512_OMEGA2_ARCHITECTURE = "tokencom_gaussian_quant_16x512_4tokens_v1"
LEGACY_TOKENCOM_GQ_ARCHITECTURE = "tokencom_gaussian_quant_16x64_32tokens_v1"


def transmission_metadata(model):
    if isinstance(model, (GaussianQuantTokenCom, LegacyGaussianQuantTokenCom)):
        if isinstance(model, GaussianQuantTokenCom):
            quantizer = {"codebook": "scrambled_sobol_inverse_normal",
                         "quantizer_score": "log_posterior_minus_beta_log_prior",
                         "prior_beta": model.prior_beta, "kl_loss_weight": model.kl_weight,
                         "posterior_logvar_range": list(model.logvar_range),
                         "tdc_rate_units": "bits",
                         "tdc_reduction": "sum_tokens_mean_images"}
            if isinstance(model, ChannelTrainedGaussianQuantTokenCom):
                quantizer.update(training_channel="hard_16qam_awgn_hard_demodulation",
                                 encoder_gradient=("posterior_mean_identity_straight_through" if model.direct_ste
                                                   else "soft_gq_qam_transition_straight_through"),
                                 softmax_temperature=None if model.direct_ste else model.softmax_temperature,
                                 codebook_trainable=False)
                if model.anneal_temperature:
                    quantizer["temperature_schedule"] = {
                        "start": 2.0, "end": 1.0, "hold_through_epoch": 20,
                        "decay_end_epoch": 100, "interpolation": "linear"}
                if model.commitment_weight:
                    quantizer.update(commitment_weight=model.commitment_weight,
                                     commitment_target="prechannel_selected_codeword",
                                     commitment_reduction="mean_images_tokens_dimensions",
                                     task_loss="cross_entropy_plus_tdc_plus_commitment")
        else:
            quantizer = {"codebook": "fixed_standard_gaussian_after_training",
                         "codeword_usage_correction": model.omega}
        return {"transmission": "gaussian_quant_16qam_awgn",
                "codebook_size": model.codebook_size,
                "codeword_dimension": model.codeword_dim,
                "codebook_seed": model.codebook_seed,
                "tokens_per_image": model.num_tokens,
                "qam_symbols_per_image": model.num_tokens,
                "index_bits_per_image": model.num_tokens * 4,
                "tdc_target_bits_per_token": model.tdc.target_nats / math.log(2),
                "tdc_alpha_bits": model.tdc.alpha_nats / math.log(2),
                "tdc_update_beta": model.tdc.beta,
                "task_loss": "cross_entropy_plus_tdc",
                **quantizer,
                "adversarial_training": False,
                "ot_training": False}
    return {}


def build_model(method, snr, architecture=None):
    if method == "tokencom":
        if architecture == TOKENCOM_GQ_STE_COMMIT_ARCHITECTURE:
            return ChannelTrainedGaussianQuantTokenCom(snr=snr, kl_weight=0.1,
                                                       direct_ste=True, commitment_weight=0.01)
        if architecture == TOKENCOM_GQ_ANNEAL_ARCHITECTURE:
            return ChannelTrainedGaussianQuantTokenCom(snr=snr, kl_weight=0.1, anneal_temperature=True)
        if architecture == TOKENCOM_GQ_DIRECT_STE_ARCHITECTURE:
            return ChannelTrainedGaussianQuantTokenCom(snr=snr, kl_weight=0.1, direct_ste=True)
        if architecture == TOKENCOM_GQ_T1_KL02_ARCHITECTURE:
            return ChannelTrainedGaussianQuantTokenCom(snr=snr, softmax_temperature=1.0, kl_weight=0.2)
        for target_bits, target_architecture in GQ_TARGET_ARCHITECTURES.items():
            if architecture == target_architecture:
                return ChannelTrainedGaussianQuantTokenCom(snr=snr, softmax_temperature=1.0, kl_weight=0.1, target_bits=target_bits)
        if architecture in GQ_PRIOR_ARCHITECTURES.values():
            model = ChannelTrainedGaussianQuantTokenCom(snr=snr, softmax_temperature=1.0, kl_weight=0.1)
            model.prior_beta = next(beta for beta, arch in GQ_PRIOR_ARCHITECTURES.items() if arch == architecture)
            return model
        if architecture in (None, TOKENCOM_GQ_ARCHITECTURE):
            return ChannelTrainedGaussianQuantTokenCom(snr=snr)
        if architecture == TOKENCOM_GQ_T1_KL001_ARCHITECTURE:
            return ChannelTrainedGaussianQuantTokenCom(snr=snr, softmax_temperature=1.0, kl_weight=0.01)
        if architecture == TOKENCOM_GQ_T2_ARCHITECTURE:
            return ChannelTrainedGaussianQuantTokenCom(snr=snr, softmax_temperature=2.0, kl_weight=0.1)
        if architecture == REFERENCE_GQ_ARCHITECTURE:
            return GaussianQuantTokenCom(snr=snr)
        if architecture == TOKENCOM_GQ_512_OMEGA1_ARCHITECTURE:
            return LegacyGaussianQuantTokenCom(snr=snr, codeword_dim=512, omega=1.0)
        if architecture == TOKENCOM_GQ_512_OMEGA2_ARCHITECTURE:
            return LegacyGaussianQuantTokenCom(snr=snr, codeword_dim=512, omega=2.0)
        if architecture == LEGACY_TOKENCOM_GQ_ARCHITECTURE:
            return LegacyGaussianQuantTokenCom(snr=snr, codeword_dim=64, omega=2.0)
        raise ValueError(f"Unsupported TokenCom Gaussian Quant architecture: {architecture}")
    raise ValueError("This package supports only TokenCom-GQ")


def matches_checkpoint_method(method, checkpoint):
    return checkpoint.get("method") == method


def forward_loss(method, model, images, labels, channel, epoch):
    output = model(images, channel)
    if isinstance(output, tuple):
        logits, extra, group_kl = output
        model.pending_group_kl = group_kl.detach()
    else:
        logits = output
        extra = logits.new_zeros(())
    ce = F.cross_entropy(logits, labels)
    return ce + extra, logits, ce, extra


def make_loaders(args):
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((.4914, .4822, .4465), (.2023, .1994, .2010)),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((.4914, .4822, .4465), (.2023, .1994, .2010)),
    ])
    training = datasets.CIFAR10(args.data_root, train=True, download=False,
                                transform=train_transform)
    testing = datasets.CIFAR10(args.data_root, train=False, download=False,
                               transform=test_transform)
    workers = args.workers
    train_loader = DataLoader(training, batch_size=args.batch_size, shuffle=True,
                              num_workers=workers, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(testing, batch_size=args.batch_size, shuffle=False,
                             num_workers=workers, pin_memory=torch.cuda.is_available())
    return train_loader, test_loader


@torch.no_grad()
def evaluate(args, model, loader, device, channel, epoch):
    model.eval()
    correct = count = 0
    ce_total = extra_total = 0.0
    token_errors = token_count = 0
    token_histogram = torch.zeros(channel.M, dtype=torch.long)
    for batch in loader:
        images, labels = batch[:2]
        images, labels = images.to(device), labels.to(device)
        _, logits, ce, extra = forward_loss(
            args.method, model, images, labels, channel, epoch)
        size = len(images)
        count += size
        correct += (logits.argmax(1) == labels).sum().item()
        ce_total += ce.item() * size
        extra_total += extra.item() * size
        sent = model.last_sent_indices
        received = model.last_received_indices
        token_histogram += torch.bincount(
            sent.reshape(-1).cpu(), minlength=len(token_histogram))
        token_errors += (sent != received).sum().item()
        token_count += sent.numel()
    result = {"test_accuracy": correct / count, "test_ce": ce_total / count,
              "test_extra_loss": extra_total / count}
    result["token_usage_counts"] = token_histogram.tolist()
    result["active_codewords"] = int((token_histogram > 0).sum())
    result["qam_symbol_error_rate"] = token_errors / token_count
    constellation = torch.as_tensor(channel.constellation, dtype=torch.float64)
    energy = constellation.square().sum(1)
    result["mean_tx_energy_per_symbol"] = float((energy * token_histogram).sum() / token_count)
    result.update(transmission_metadata(model))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("tokencom",), default="tokencom")
    parser.add_argument("--data-root", type=Path, default=TOKENCOM / "data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--full-train", action="store_true", default=True,
                        help="Use all 50,000 CIFAR-10 training images for the task.")
    parser.add_argument("--resume", type=Path,
                        help="Resume a full-data run from its last.pt in the same output directory.")
    parser.add_argument("--checkpoint-every", type=int, default=5,
                        help="Save a recoverable full-data checkpoint every N epochs.")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--snr", type=float, default=12.0)
    parser.add_argument("--device", default="auto")
    prior_options = parser.add_mutually_exclusive_group()
    prior_options.add_argument("--gq-ste-commitment", action="store_true",
                               help="Direct STE with TDC=0.1 and prechannel commitment MSE weight=0.01")
    prior_options.add_argument("--gq-anneal-temperature", action="store_true",
                               help="Soft-gradient GQ with T=2 through epoch 20, linearly reaching T=1 at epoch 100")
    prior_options.add_argument("--gq-direct-ste", action="store_true",
                               help="Direct mean STE with prior beta=1, TDC weight=0.1 and KL target=4 bits")
    prior_options.add_argument("--gq-target-bits", type=float, choices=GQ_TARGET_ARCHITECTURES,
                               help="KL bits per token with T=1, prior beta=1 and TDC weight=0.1")
    prior_options.add_argument("--gq-tdc-weight", type=float, choices=[0.01, 0.1, 0.2, 1.0],
                               help="TokenCom TDC weight with T=1 and prior beta=1")
    prior_options.add_argument("--gq-prior-beta", type=float, choices=GQ_PRIOR_ARCHITECTURES,
                               help="TokenCom prior weight with T=1 and TDC=0.1")
    prior_options.add_argument("--gq-prior2", dest="gq_prior_beta", action="store_const", const=2.0,
                        help="Use the TokenCom T=1, TDC=0.1, prior beta=2 configuration")
    args = parser.parse_args()
    if not args.resume and not (args.gq_anneal_temperature or args.gq_direct_ste or
                                any(x is not None for x in (args.gq_prior_beta,
                                    args.gq_tdc_weight, args.gq_target_bits))):
        args.gq_ste_commitment = True
    if args.epochs < 1 or args.batch_size < 1 or args.checkpoint_every < 1:
        parser.error("epochs, batch size, and checkpoint interval must be positive")
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        parser.error("output directory is not empty")
    if args.resume and args.resume.resolve().parent != args.output.resolve():
        parser.error("--resume must point to last.pt inside --output")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else torch.device(args.device)
    # Resume each GQ experiment at its saved symbol budget. Fresh runs use 16x512.
    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    tokencom_arch = GQ_PRIOR_ARCHITECTURES.get(args.gq_prior_beta, TOKENCOM_GQ_ARCHITECTURE)
    if args.gq_ste_commitment:
        tokencom_arch = TOKENCOM_GQ_STE_COMMIT_ARCHITECTURE
    if args.gq_anneal_temperature:
        tokencom_arch = TOKENCOM_GQ_ANNEAL_ARCHITECTURE
    if args.gq_direct_ste:
        tokencom_arch = TOKENCOM_GQ_DIRECT_STE_ARCHITECTURE
    if args.gq_target_bits is not None:
        tokencom_arch = GQ_TARGET_ARCHITECTURES[args.gq_target_bits]
    if args.gq_tdc_weight is not None:
        tokencom_arch = {0.01: TOKENCOM_GQ_T1_KL001_ARCHITECTURE, 0.1: TOKENCOM_GQ_T1_ARCHITECTURE,
                         0.2: TOKENCOM_GQ_T1_KL02_ARCHITECTURE, 1.0: TOKENCOM_GQ_ARCHITECTURE}[args.gq_tdc_weight]
    if args.method == "tokencom" and checkpoint is not None:
        if (args.gq_ste_commitment or args.gq_anneal_temperature or args.gq_direct_ste or args.gq_tdc_weight is not None or args.gq_target_bits is not None) and checkpoint["config"]["architecture"] != tokencom_arch:
            parser.error("Requested TDC configuration does not match the saved architecture")
        tokencom_arch = checkpoint["config"]["architecture"]
        if args.gq_prior_beta is not None and tokencom_arch != GQ_PRIOR_ARCHITECTURES[args.gq_prior_beta]:
            parser.error("Requested prior weight does not match the saved architecture")
    model = build_model(args.method, args.snr, architecture=tokencom_arch)
    model = model.to(device)
    train_loader, test_loader = make_loaders(args)
    channel = QAM(16, args.snr)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=60, gamma=.5)
    args.output.mkdir(parents=True, exist_ok=True)
    config = {**vars(args), "data_root": str(args.data_root.resolve()),
              "output": str(args.output.resolve()),
              "resume": str(args.resume.resolve()) if args.resume else None,
              "train_examples": len(train_loader.dataset),
              "test_examples": len(test_loader.dataset),
              "model_selection": "highest_test_accuracy",
              "test_used_for_model_selection": True,
              "architecture": tokencom_arch,
              **transmission_metadata(model)}
    first_epoch, best, best_epoch, final_test = 1, -1.0, 0, None
    if args.resume:
        previous = checkpoint["config"]
        if (checkpoint.get("task") != "cifar10_classification_comparison_four"
                or not matches_checkpoint_method(args.method, checkpoint)
                or not previous.get("full_train")
                or any(previous.get(key) != config.get(key)
                       for key in ("architecture", "seed", "snr", "batch_size",
                                   "train_examples", "test_examples"))):
            raise ValueError("Resume checkpoint does not match this full-data run")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        first_epoch = checkpoint["epoch"] + 1
        best = checkpoint.get("best_accuracy", -1.0)
        best_epoch = checkpoint.get("best_epoch", 0)
        final_test = checkpoint["test_metrics"]
        best_path = args.output / "best.pt"
        if best_path.is_file():
            saved_best = torch.load(best_path, map_location="cpu", weights_only=False)
            if (matches_checkpoint_method(args.method, saved_best)
                    and saved_best["config"].get("architecture") == config["architecture"]
                    and saved_best.get("best_accuracy", -1.0) > best):
                best = saved_best["best_accuracy"]
                best_epoch = saved_best["epoch"]
        random.setstate(checkpoint["rng"]["python"])
        np.random.set_state(checkpoint["rng"]["numpy"])
        torch.set_rng_state(checkpoint["rng"]["torch"])
        if device.type == "cuda" and checkpoint["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state_all(checkpoint["rng"]["cuda"])
        if first_epoch > args.epochs:
            raise ValueError("Checkpoint has already reached the requested epoch")
    else:
        (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    reference_gq = isinstance(model, GaussianQuantTokenCom)
    channel_trained_gq = isinstance(model, ChannelTrainedGaussianQuantTokenCom)
    convert_for_evaluation = args.method == "tokencom" and not channel_trained_gq
    with (args.output / "history.csv").open(
            "a" if args.resume else "w", newline="", encoding="utf-8") as stream:
        fields = ["epoch", "train_ce", "train_extra_loss", "train_accuracy",
                  "test_accuracy", "test_ce", "best_accuracy", "is_best"]
        if reference_gq:
            fields += ["kl_bits_per_token", "kl_bits_min", "kl_bits_max", "tdc_lambda"]
        if channel_trained_gq:
            fields.append("train_qam_symbol_error_rate")
            if model.anneal_temperature:
                fields.append("softmax_temperature")
            if model.commitment_weight:
                fields += ["train_commitment_mse", "train_weighted_tdc"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        if not args.resume:
            writer.writeheader()
        for epoch in range(first_epoch, args.epochs + 1):
            if channel_trained_gq:
                model.set_training_epoch(epoch)
            model.train()
            count = correct = 0
            if channel_trained_gq:
                train_symbol_errors = torch.zeros((), dtype=torch.long, device=device)
                train_symbol_count = 0
            ce_total = extra_total = 0.0
            commitment_total = weighted_tdc_total = 0.0
            if reference_gq:
                bits_sum = torch.zeros((), device=device, dtype=torch.float64)
                bits_min = torch.full((), float("inf"), device=device)
                bits_max = torch.zeros((), device=device)
            for batch in train_loader:
                images, labels = batch[:2]
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss, logits, ce, extra = forward_loss(
                    args.method, model, images, labels, channel, epoch)
                loss.backward()
                optimizer.step()
                if args.method == "tokencom":
                    group_kl = model.pending_group_kl
                    if channel_trained_gq:
                        train_symbol_errors += (model.last_received_indices != model.last_sent_indices).sum()
                        train_symbol_count += model.last_sent_indices.numel()
                    if reference_gq:
                        bits = group_kl * model.tdc.NATS_TO_BITS
                        bits_sum += bits.sum(dtype=torch.float64)
                        bits_min = torch.minimum(bits_min, bits.min())
                        bits_max = torch.maximum(bits_max, bits.max())
                    model.tdc.update(group_kl)
                    del model.pending_group_kl
                size = len(images)
                count += size
                correct += (logits.argmax(1) == labels).sum().item()
                ce_total += ce.detach().item() * size
                extra_total += extra.detach().item() * size
                if channel_trained_gq and model.commitment_weight:
                    commitment_total += model.last_commitment_mse.item() * size
                    weighted_tdc_total += model.last_weighted_tdc.item() * size
            scheduler.step()
            if convert_for_evaluation:
                model.convert()

            # Reuse identical channel noise for every epoch when selecting the
            # best checkpoint; preserve training RNG for reproducible resume.
            training_torch_rng = torch.get_rng_state()
            training_cuda_rng = (torch.cuda.get_rng_state_all()
                                 if device.type == "cuda" else None)
            torch.manual_seed(args.seed + 100000)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(args.seed + 100000)
            test = evaluate(args, model, test_loader, device, channel, epoch)
            torch.set_rng_state(training_torch_rng)
            if training_cuda_rng is not None:
                torch.cuda.set_rng_state_all(training_cuda_rng)
            final_test = test
            is_best = test["test_accuracy"] > best
            if is_best:
                best = test["test_accuracy"]
                best_epoch = epoch
                state = {"task": "cifar10_classification_comparison_four",
                         "method": args.method, "epoch": epoch,
                         "model": model.state_dict(), "config": config,
                         "test_metrics": test, "best_accuracy": best,
                         "selection_metric": "test_accuracy"}
                temporary = args.output / "best.tmp"
                torch.save(state, temporary)
                temporary.replace(args.output / "best.pt")
            if convert_for_evaluation and epoch < args.epochs:
                model.converted.fill_(False)
            if args.full_train and (epoch % args.checkpoint_every == 0
                                    or epoch == args.epochs):
                state = {"task": "cifar10_classification_comparison_four",
                         "method": args.method, "epoch": epoch,
                         "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict(), "config": config,
                         "test_metrics": test, "best_accuracy": best,
                         "best_epoch": best_epoch,
                         "rng": {"python": random.getstate(),
                                 "numpy": np.random.get_state(),
                                 "torch": torch.get_rng_state(),
                                 "cuda": torch.cuda.get_rng_state_all()
                                 if device.type == "cuda" else None}}
                temporary = args.output / "last.tmp"
                torch.save(state, temporary)
                temporary.replace(args.output / "last.pt")
                if epoch == args.epochs:
                    final_path = args.output / "final.pt"
                    temporary = args.output / "final.tmp"
                    torch.save(state, temporary)
                    temporary.replace(final_path)
            row = {"epoch": epoch, "train_ce": ce_total / count,
                   "train_extra_loss": extra_total / count,
                   "train_accuracy": correct / count,
                   "test_accuracy": test["test_accuracy"],
                   "test_ce": test["test_ce"],
                   "best_accuracy": best,
                   "is_best": is_best}
            if reference_gq:
                row.update(kl_bits_per_token=bits_sum.item() / (count * model.num_tokens),
                           kl_bits_min=bits_min.item(), kl_bits_max=bits_max.item(),
                           tdc_lambda=model.tdc.lambda_mean.item())
            if channel_trained_gq:
                row["train_qam_symbol_error_rate"] = train_symbol_errors.item() / train_symbol_count
                if model.anneal_temperature:
                    row["softmax_temperature"] = model.softmax_temperature
                if model.commitment_weight:
                    row.update(train_commitment_mse=commitment_total / count,
                               train_weighted_tdc=weighted_tdc_total / count)
            writer.writerow(row)
            stream.flush()
            print(json.dumps(row), flush=True)
    if args.full_train:
        (args.output / "final_test_metrics.json").write_text(
            json.dumps({"final_accuracy": final_test["test_accuracy"],
                        "best_accuracy": best, "best_epoch": best_epoch,
                        "selection": "highest_test_accuracy",
                        "test_used_for_model_selection": True,
                        "epoch": args.epochs,
                        "train_examples": len(train_loader.dataset),
                        "test_examples": len(test_loader.dataset),
                         **final_test,
                        **transmission_metadata(model)}, indent=2),
            encoding="utf-8")


if __name__ == "__main__":
    main()
