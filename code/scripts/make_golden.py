"""Gera o conjunto de dados golden do agendamento (300 casos, sem texto de questões).

Grava data/golden/golden_v1.jsonl (um caso por linha) e golden_v1.meta.json (semente, versão do FSRS, política usada na
verdade do nível 2 e contagens). A mesma semente dá sempre o mesmo ficheiro.

Uso: python -m scripts.make_golden [--out data/golden] [--seed 20261114]
"""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from app.scheduling.golden import CATEGORY_COUNTS, GOLDEN_SEED, POLICY, generate_cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="data/golden")
    parser.add_argument("--seed", type=int, default=GOLDEN_SEED)
    args = parser.parse_args()
    cases = generate_cases(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "golden_v1.jsonl").write_text("\n".join(case.to_json() for case in cases) + "\n", encoding="utf-8")
    meta = {
        "version": "golden_v1", "seed": args.seed, "cases": len(cases), "categories": CATEGORY_COUNTS,
        "fsrs_package": version("fsrs"), "fsrs_parameters": "21 pesos por defeito do py-fsrs, retenção desejada 0,9, sem fuzzing",
        "level1": "estado de memória e data da próxima revisão calculados pelo FSRS sobre o histórico",
        "level2": f"decisão do orquestrador FsrsOrchestrator com limiares provisórios: {asdict(POLICY)}",
        "decisions": dict(Counter(f"{c.decision['form']}/{c.decision['source']}" for c in cases)),
        "note": "sem texto de questões; a verdade do nível 2 é a política provisória do próprio trabalho",
    }
    (out / "golden_v1.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(cases)} casos em {out / 'golden_v1.jsonl'}")
    print("decisões:", meta["decisions"])


if __name__ == "__main__":
    main()
