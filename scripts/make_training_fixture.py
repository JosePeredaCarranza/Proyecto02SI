"""Convertir scores FICTICIOS escritos a mano al contrato de Renzo; nunca llama LLMs."""
from pathlib import Path

from src.common import LOG, fingerprint, parser, read_json, run
from src.data_contracts import LABELS, TEACHER_FIELDS, input_hash, load_tickets, softmax, write_csv


def main():
    p = parser(__doc__)
    p.add_argument("--fixtures", default="tests/fixtures")
    args = p.parse_args()
    root = Path(args.fixtures)
    tickets = load_tickets(root / "train.csv", "train")
    scores_by_id = read_json(root / "teacher_scores.json")
    if set(scores_by_id) != {t.id for t in tickets} or any(not t.origen.startswith("fixture") for t in tickets):
        raise ValueError("Este generador solo admite los IDs de fixtures sintéticos.")
    rows = []
    for ticket in tickets:
        scores = scores_by_id[ticket.id]
        probs = softmax(scores)
        rows.append({"id": ticket.id, "etiqueta_profesor": LABELS[max(range(4), key=lambda i: scores[i])],
                     **{f"score_{x}": scores[i] for i, x in enumerate(LABELS)},
                     **{f"prob_{x}": probs[i] for i, x in enumerate(LABELS)},
                     "model_id": "fixture/manual-scores", "prompt_version": "fixture-no-llm-v1",
                     "input_sha256": input_hash(ticket), "run_hash": fingerprint(scores_by_id),
                     "score_method": "fixture_manual_scores", "prob_temperature": 1})
    write_csv(root / "teacher_outputs.csv", rows, TEACHER_FIELDS)
    LOG.info("%d salidas FICTICIAS creadas; no son resultados del profesor.", len(rows))


if __name__ == "__main__":
    run(main)
