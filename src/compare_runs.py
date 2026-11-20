"""Comprobar controles experimentales de un par duro/KD sin abrir el test."""
from pathlib import Path

from .common import LOG, parser, read_json, run


def compare_records(hard, kd):
    if hard.get("mode") != "hard" or kd.get("mode") != "kd":
        raise ValueError("Se requiere primero corrida hard y después kd.")
    for record in (hard, kd):
        if record.get("status") != "completed" or record.get("test_used") is not False:
            raise ValueError("Las corridas deben estar completas y no haber usado test.")
    controls = ("purpose", "backend", "identity", "input_sha256", "initial_state_sha256",
                "categories", "label_to_id", "teacher", "train_count", "val_count", "optimizer",
                "gradient_clip_norm", "optimizer_steps", "dtype", "device", "selection", "val_used")
    differences = [key for key in controls if hard.get(key) != kd.get(key)]
    # alpha/T afectan únicamente la condición KD; el presupuesto restante es común.
    a = {k: v for k, v in hard["config"].items() if k not in ("alpha", "temperature")}
    b = {k: v for k, v in kd["config"].items() if k not in ("alpha", "temperature")}
    if a != b:
        differences.append("config (excepto alpha/T)")
    if differences:
        raise ValueError(f"Comparación no controlada; difieren: {differences}")
    return {"comparable": True, "purpose": hard["purpose"], "optimizer_steps_each": hard["optimizer_steps"],
            "initial_state_sha256": hard["initial_state_sha256"], "test_used": False}


def main():
    p = parser("Comparar condiciones E2/E3 desde sus training_config.json.")
    p.add_argument("--hard", required=True, help="Carpeta del checkpoint duro.")
    p.add_argument("--kd", required=True, help="Carpeta del checkpoint KD.")
    args = p.parse_args()
    report = compare_records(read_json(Path(args.hard) / "training_config.json"),
                             read_json(Path(args.kd) / "training_config.json"))
    LOG.info("Condiciones comparables: %s", report)


if __name__ == "__main__":
    run(main)
