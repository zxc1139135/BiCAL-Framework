from __future__ import annotations

import argparse
import json

import numpy as np

from .attack import BiCALCalibrator, BiCALSignals
from .benchmarks import export_hf_benchmark
from .experiment import calibrate_and_evaluate, extract_signals
from .io import read_jsonl, write_jsonl
from .wikidata import attach_corpus_frequencies, build_time_labels, fetch_labels, write_raw_labels



def fetch_wikidata_command(args: argparse.Namespace) -> None:
    labels = fetch_labels(args.entity_type, args.limit, args.user_agent, page_size=args.page_size, pause_seconds=args.pause)
    write_raw_labels(args.output, labels, args.entity_type)
    print(json.dumps({"records": len(labels), "output": args.output}))


def build_time_labels_command(args: argparse.Namespace) -> None:
    labels = build_time_labels(args.start_year, args.end_year)
    write_raw_labels(args.output, labels, "TIME")
    print(json.dumps({"records": len(labels), "output": args.output}))


def frequency_command(args: argparse.Namespace) -> None:
    count = attach_corpus_frequencies(args.entities, args.corpus, args.output, text_field=args.text_field, roles=args.roles)
    print(json.dumps({"records": count, "output": args.output}))


def fit_command(args: argparse.Namespace) -> None:
    rows = list(read_jsonl(args.input))
    signals = [BiCALSignals(float(row["csw_residual"]), float(row["ld_residual"])) for row in rows]
    calibrator = BiCALCalibrator.fit(signals, alpha=args.alpha)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump({"mean": calibrator.mean.tolist(), "scale": calibrator.scale.tolist(), "alpha": calibrator.alpha}, handle, indent=2)


def score_command(args: argparse.Namespace) -> None:
    with open(args.state, "r", encoding="utf-8") as handle:
        state = json.load(handle)
    calibrator = BiCALCalibrator(
        mean=np.asarray(state["mean"], dtype=float),
        scale=np.asarray(state["scale"], dtype=float),
        alpha=float(state["alpha"]),
    )
    output = []
    for row in read_jsonl(args.input):
        result = dict(row)
        result["score"] = calibrator.score(BiCALSignals(float(row["csw_residual"]), float(row["ld_residual"])))
        output.append(result)
    write_jsonl(args.output, output)


def prepare_command(args: argparse.Namespace) -> None:
    count = export_hf_benchmark(
        repo_id=args.repo_id,
        output=args.output,
        dataset_name=args.dataset_name,
        config=args.dataset_config,
        split=args.split,
        token=args.token,
        revision=args.revision,
    )
    print(json.dumps({"records": count, "output": args.output}))


def extract_command(args: argparse.Namespace) -> None:
    summary = extract_signals(
        config_path=args.config,
        input_path=args.input,
        output_path=args.output,
        model_id=args.model,
        revision=args.revision,
        srl_archive=args.srl_archive,
        vocabulary_path=args.vocabulary,
        srl_worker_command=args.srl_worker_command,
        dtype=args.dtype,
        device_map=args.device_map,
        neighborhood_device=args.neighborhood_device,
    )
    print(json.dumps(summary))


def evaluate_command(args: argparse.Namespace) -> None:
    print(json.dumps(calibrate_and_evaluate(args.config, args.input, args.output_dir), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="BiCAL experiment tools")
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare", help="Export a paper benchmark to normalized JSONL")
    prepare.add_argument("--repo-id", required=True)
    prepare.add_argument("--dataset-name", required=True)
    prepare.add_argument("--dataset-config")
    prepare.add_argument("--split", required=True)
    prepare.add_argument("--revision")
    prepare.add_argument("--token")
    prepare.add_argument("--output", required=True)
    prepare.set_defaults(func=prepare_command)

    wikidata = sub.add_parser("fetch-wikidata", help="Fetch replacement labels from the public Wikidata SPARQL service")
    wikidata.add_argument("--entity-type", choices=["ENTITY", "LOCATION"], required=True)
    wikidata.add_argument("--limit", type=int, required=True)
    wikidata.add_argument("--output", required=True)
    wikidata.add_argument("--user-agent", required=True, help="Descriptive contact string required by the public service policy")
    wikidata.add_argument("--page-size", type=int, default=500)
    wikidata.add_argument("--pause", type=float, default=1.0)
    wikidata.set_defaults(func=fetch_wikidata_command)

    time_labels = sub.add_parser("build-time-labels", help="Build deterministic temporal replacement labels")
    time_labels.add_argument("--start-year", type=int, required=True)
    time_labels.add_argument("--end-year", type=int, required=True)
    time_labels.add_argument("--output", required=True)
    time_labels.set_defaults(func=build_time_labels_command)

    frequency = sub.add_parser("attach-frequencies", help="Measure replacement frequency per million tokens on the selected corpus")
    frequency.add_argument("--entities", required=True)
    frequency.add_argument("--corpus", required=True)
    frequency.add_argument("--output", required=True)
    frequency.add_argument("--text-field", default="text")
    frequency.add_argument("--roles", default="ARG0,ARG1,ARG2,ARGM-LOC,ARGM-TMP")
    frequency.set_defaults(func=frequency_command)

    extract = sub.add_parser("extract", help="Build controls and compute calibrated CSW/LD")
    extract.add_argument("--config", required=True)
    extract.add_argument("--input", required=True)
    extract.add_argument("--output", required=True)
    extract.add_argument("--model", required=True)
    extract.add_argument("--revision")
    srl_source = extract.add_mutually_exclusive_group(required=True)
    srl_source.add_argument("--srl-archive")
    srl_source.add_argument("--srl-worker-command")
    extract.add_argument("--vocabulary", required=True)
    extract.add_argument("--dtype", default="bfloat16")
    extract.add_argument("--device-map", default="auto")
    extract.add_argument("--neighborhood-device", type=int, default=-1)
    extract.set_defaults(func=extract_command)

    fit = sub.add_parser("fit")
    fit.add_argument("--input", required=True)
    fit.add_argument("--output", required=True)
    fit.add_argument("--alpha", type=float, default=0.60)
    fit.set_defaults(func=fit_command)

    score = sub.add_parser("score")
    score.add_argument("--state", required=True)
    score.add_argument("--input", required=True)
    score.add_argument("--output", required=True)
    score.set_defaults(func=score_command)

    evaluation = sub.add_parser("evaluate", help="Standardize, fuse, and compute paper metrics")
    evaluation.add_argument("--config", required=True)
    evaluation.add_argument("--input", required=True)
    evaluation.add_argument("--output-dir", required=True)
    evaluation.set_defaults(func=evaluate_command)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
