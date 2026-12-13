"""Run one frozen VI cell using the original unified trainer and hard posterior sampler."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from .freeze import build as frozen_protocol, digest, FROZEN, NAMES, PROTOCOL, ROOT, read

sys.path.insert(0, str(ROOT / "test/AAAI/unified_camera_ready"))
import fit as core
from Python import model as archive_model
import torch
from torch.optim.optimizer import register_optimizer_step_post_hook


def check_thinner_weights(state, p, depth):
    """Verify the archived five contiguous-block masks in every saved flow cycle."""
    half = p // 2
    boundaries = (0, half, p, p + half, 2 * p, 2 * p + 1)
    masks = {k: v for k, v in state.items() if k.startswith("posterior_flow.layers.") and k.endswith(".mask")}
    if len(masks) != 5 * depth:
        raise ValueError("Thinner partition layer count differs from the pilot")
    for i in range(5 * depth):
        block = i % 5
        expected = torch.arange(boundaries[block], boundaries[block+1])
        updated = (~masks[f"posterior_flow.layers.{i}.mask"]).nonzero().flatten().cpu()
        if not torch.equal(updated, expected):
            raise ValueError(f"Thinner partition mask differs from the pilot at layer {i}")


def fixed_readout(trainer):
    """Retain a single state after its optimizer step, then finish the original fit."""
    def run(cfg, data, donor, out):
        epoch = cfg["posterior_selection"]["epoch"]
        model = None
        selected_state = None
        steps = 0
        original_build = archive_model.build_flow_vi

        def build_model(*args, **kwargs):
            nonlocal model
            if model is not None:
                raise RuntimeError("Expected one trained flow per cell")
            model = original_build(*args, **kwargs)
            return model

        def retain(optimizer, args, kwargs):
            nonlocal selected_state, steps
            steps += 1
            if steps == epoch:
                selected_state = core.fw.save_model_state(model)

        with ExitStack() as stack:
            stack.enter_context(patch.object(core, "build_flow_vi", build_model))
            stack.enter_context(patch.object(archive_model, "build_flow_vi", build_model))
            hook = register_optimizer_step_post_hook(retain)
            stack.callback(hook.remove)
            draw, meta, trace, history, _ = trainer(cfg, data, donor, out)
        if steps != cfg["full_budget"] or selected_state is None or model is None:
            raise RuntimeError("Fixed readout or full training budget missing")
        record, = history.loc[history.epoch == epoch].to_dict("records")
        core.fw.load_model_state(model, selected_state, device=torch.device("cpu"))
        model.generative_model.set_tau(cfg["temperature"])
        meta.update(native_selected_epoch=meta["selected_epoch"], native_selected_checkpoint=meta["selected_checkpoint"],
                    native_selected_score=meta["selected_score"], selected_epoch=epoch,
                    selected_checkpoint=int(record["ckpt_id"] if "ckpt_id" in record else epoch // cfg["checkpoint_spacing"]),
                    selected_temperature=cfg["temperature"], selected_score=float(record["selection_value"]))
        if cfg["setting"] == "logistic_raw_scale":
            meta["validation_nll"] = float(record["validation_nll"])
        return draw, meta, trace, history, selected_state
    return run


def run(args):
    protocol = read(PROTOCOL)
    if protocol != frozen_protocol():
        raise ValueError("A source or configuration differs from the frozen protocol")
    cfg = {**protocol["settings"][args.setting][args.method], "seed": args.seed}
    case = read(args.case)
    if (case["setting"], case["seed"]) != (args.setting, args.seed):
        raise ValueError("Case and requested cell differ")
    fit_file = ROOT / case["donor_fit"]
    if "donor_fit_sha256" in case and digest(fit_file) != case["donor_fit_sha256"]:
        raise ValueError("Donor fit differs from the case")
    donor_data_hash = read(fit_file).get("data_sha256")
    if donor_data_hash and donor_data_hash != case["data_sha256"]:
        raise ValueError("Donor belongs to a different simulation data file")
    out = args.out.resolve()
    protocol_hash = digest(PROTOCOL)
    case_hash = digest(args.case)
    if out.exists():
        saved = read(out / "fit.json")
        if (saved["config"], saved["protocol_sha256"], saved["case_sha256"]) != (cfg, protocol_hash, case_hash):
            raise ValueError(f"Existing cell differs from the request: {out}")
        for filename, field in (("selected.pt", "weights_sha256"), ("posterior.npz", "posterior_sha256")):
            if core.digest(out / filename) != saved[field]:
                raise ValueError(f"Existing fit has a changed {filename}")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f".{out.name}_") as temp:
        # Publish only a complete cell. Serialization and scoring are outside the fit clock.
        working = Path(temp) / "fit"
        working.mkdir()
        config_file = working / "config.json"
        config_file.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        with ExitStack() as stack:
            if args.method == "rat":
                name = "binary" if args.setting == "logistic_raw_scale" else "stagewise"
                stack.enter_context(patch.object(core, name, fixed_readout(getattr(core, name))))
            core.fit(cfg, case, working, config_file)
        if args.method == "semantic_affine_control":
            state = torch.load(working / "selected.pt", weights_only=True, map_location="cpu")
            check_thinner_weights(state, case["p"], cfg["K"])
        metadata = read(working / "fit.json")
        hashes = protocol["source_sha256"]
        combined = hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        metadata.update(protocol_sha256=protocol_hash, source_sha256=hashes, code_sha256=combined,
                        case_sha256=case_hash, config_path=str(out / "config.json"),
                        case_path=str(args.case.resolve()), method_name=NAMES[args.method],
                        checkpoint_rule="fixed_global_epoch" if args.method == "rat" else cfg["checkpoint_statistic"])
        (working / "fit.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        working.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", choices=FROZEN, required=True)
    parser.add_argument("--method", choices=NAMES, required=True)
    parser.add_argument("--seed", type=int, choices=range(400, 410), required=True)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
