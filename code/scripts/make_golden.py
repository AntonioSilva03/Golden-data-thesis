"""Gera o conjunto de dados golden do agendamento (300 casos por defeito, sem texto de questões).

Grava <out>/<name>.jsonl (um caso por linha) e <out>/<name>.meta.json (semente, versão do FSRS, política usada na
verdade do nível 2 e contagens). A mesma semente, o mesmo --scale e a mesma versão do código dão sempre o mesmo ficheiro.

Uso: python -m scripts.make_golden [--out data/golden] [--seed 20261114] [--name golden_v1] [--scale 1] [--force]

Para um conjunto maior ou independente, usar outro nome e, de preferência, outra semente, por exemplo
`--name golden_v2 --seed 20261201 --scale 2` (600 casos). Um conjunto maior é um conjunto novo, e não uma extensão do
golden_v1: com outra semente ou outra escala os casos mudam todos. Os identificadores de caso (1, 2, 3, ...) repetem-se de
um conjunto para outro, por isso as respostas dos modelos de cada conjunto têm de ficar em pastas diferentes. O programa
recusa-se a alterar um ficheiro que já existe com conteúdo diferente (para não estragar o golden_v1), salvo com --force.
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
    parser.add_argument("--name", default="golden_v1", help="nome do conjunto (ficheiros <name>.jsonl e <name>.meta.json)")
    parser.add_argument("--scale", type=int, default=1, help="multiplica o número de casos de cada categoria (1 = 300 casos)")
    parser.add_argument("--force", action="store_true", help="permite alterar um ficheiro que já existe com outro conteúdo")
    args = parser.parse_args()
    if args.scale < 1:
        parser.error("--scale tem de ser um inteiro maior ou igual a 1")
    counts = {category: total * args.scale for category, total in CATEGORY_COUNTS.items()}
    cases = generate_cases(args.seed, counts)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data_path, meta_path = out / f"{args.name}.jsonl", out / f"{args.name}.meta.json"
    data_text = "\n".join(case.to_json() for case in cases) + "\n"
    if data_path.exists() and data_path.read_text(encoding="utf-8") != data_text and not args.force:
        parser.error(f"{data_path} já existe com outro conteúdo; usa outro --name ou --out (ou --force, só se for de propósito)")
    meta = {
        "version": args.name, "seed": args.seed, "cases": len(cases), "categories": counts,
        "fsrs_package": version("fsrs"), "fsrs_parameters": "21 pesos por defeito do py-fsrs, retenção desejada 0,9, sem fuzzing",
        "level1": "estado de memória e data da próxima revisão calculados pelo FSRS sobre o histórico",
        "level2": f"decisão do orquestrador FsrsOrchestrator com limiares provisórios: {asdict(POLICY)}",
        "decisions": dict(Counter(f"{c.decision['form']}/{c.decision['source']}" for c in cases)),
        "note": "sem texto de questões; a verdade do nível 2 é a política provisória do próprio trabalho",
    }
    # fim de linha LF em todas as plataformas, para o ficheiro ser idêntico byte a byte ao do repositório
    for path, text in ((data_path, data_text), (meta_path, json.dumps(meta, ensure_ascii=False, indent=2))):
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
    print(f"{len(cases)} casos em {data_path}")
    print("decisões:", meta["decisions"])


if __name__ == "__main__":
    main()
