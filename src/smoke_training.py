"""Prueba CPU de ambos entrenamientos con datos y modelo explícitamente FICTICIOS."""
from pathlib import Path

from .common import LOG, config, exclusive_directory, parser, run, save_json
from .compare_runs import compare_records
from .student import state_hash
from .training import prepare_inputs, run_training


def main():
    p = parser("Smoke técnico sin red: 10 tickets sintéticos train + 4 val; no abre test.")
    p.add_argument("--fixtures", default="tests/fixtures")
    p.add_argument("--config", default="configs/training-smoke.yaml")
    p.add_argument("--output", default="results/smoke/jose_cpu")
    args = p.parse_args()
    from .fixture_student import load_fixture_bundle, load_fixture_checkpoint
    root = Path(args.fixtures)
    inputs = prepare_inputs(root / "train.csv", root / "val.csv", root / "teacher_outputs.csv",
                            root / "categories.json", config(args.config), fixture=True)
    if inputs.cfg["device"] != "cpu":
        raise ValueError("El smoke técnico debe ejecutarse en CPU.")
    output = exclusive_directory(args.output)
    records = {mode: run_training(inputs, mode, output / mode, bundle_factory=load_fixture_bundle)
               for mode in ("hard", "kd")}
    report = compare_records(records["hard"], records["kd"])
    for mode in records:
        model, _ = load_fixture_checkpoint(output / mode)
        if state_hash(model) != records[mode]["checkpoint_state_sha256"]:
            raise ValueError(f"{mode}: pesos recargados no coinciden con el checkpoint seleccionado.")
        if records[mode]["final_state_sha256"] == records[mode]["initial_state_sha256"]:
            raise ValueError(f"{mode}: los pesos no cambiaron.")
    report.update(checkpoint_reload="PASS", weights_updated="PASS", train_count=len(inputs.train),
                  val_count=len(inputs.val), warning="SMOKE_FIXTURE: no usar como resultado experimental")
    save_json(output / "smoke_report.json", report)
    LOG.info("Smoke completo: %s", report)


if __name__ == "__main__":
    run(main)
