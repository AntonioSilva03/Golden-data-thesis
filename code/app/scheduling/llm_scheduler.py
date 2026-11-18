"""Agendador baseado num modelo de linguagem (C3): prompts, leitura das respostas e pontuação sobre os dados golden.

O modelo recebe o mesmo que o orquestrador (histórico de notas, instante atual, estado FSRS e variantes disponíveis)
e devolve JSON. Há duas tarefas, pontuadas separadamente (ver app/scheduling/golden.py):

- nível 1, estado de memória e data da próxima revisão, a partir só do histórico. Duas versões do pedido:
  sch-m1 diz só o objetivo (rever quando a probabilidade de lembrar ainda é cerca de 90%); sch-m2 acrescenta a
  descrição do modelo do FSRS (estabilidade, dificuldade, retrievability), sem pesos nem fórmulas. A diferença entre
  as duas é uma ablação (H4): quanto do FSRS o modelo reproduz sozinho e quanto precisa que lho descrevam;
- nível 2, forma e origem da variante, a partir do histórico e do estado FSRS. O pedido sch-d1 enuncia as regras da
  política do orquestrador (os limiares vêm de OrchestratorConfig), porque sem elas a decisão certa não é
  adivinhável: mede-se se o modelo aplica regras explícitas, não se as descobre.

Os dados golden não têm texto de questões. `question_text` existe para a simulação e para o uso real (A1 a A4 com
texto da pergunta) e acrescenta o enunciado ao pedido; nunca é usado nos golden.

O histórico mostra, além das datas, os dias desde a revisão anterior: a aritmética de datas não é o que se mede.
"""

import re
from app.llm.json_output import extract_json_object
from app.scheduling.golden import GoldenCase, POLICY, _iso, _parse
from app.scheduling.models import RATINGS

PROMPT_VERSIONS = {"memory-goal": "sch-m1", "memory-fsrs": "sch-m2", "decision": "sch-d1"}
LEVELS = tuple(PROMPT_VERSIONS)

_INTRO = (
    "És o agendador de revisões de um sistema de estudo com repetição espaçada. Cada cartão tem um histórico de "
    "revisões, com a data e hora (UTC) e a nota que o aluno deu: 1 = Again (não se lembrou), 2 = Hard (lembrou-se "
    "com dificuldade), 3 = Good (lembrou-se), 4 = Easy (lembrou-se sem esforço)."
)

_FSRS_DESCRIPTION = (
    "\n\nComo o FSRS modela a memória de um cartão: cada cartão tem uma estabilidade S (o número de dias que a "
    "probabilidade de lembrar demora a descer de 100% para 90%), uma dificuldade D (de 1, fácil, a 10, difícil) e uma "
    "retrievability R (a probabilidade de se lembrar agora, que desce com o tempo desde a última revisão, mais "
    "devagar quanto maior for S). Depois de cada revisão a memória atualiza-se: lembrar-se faz S crescer, mais "
    "quando a revisão é feita com R baixa e menos quando D é alta, a nota Hard dá menos "
    "crescimento e a nota Easy mais; uma nota 1 reduz muito S e aumenta D. O primeiro contacto com o cartão dá uma estabilidade inicial "
    "que depende da nota. A próxima revisão marca-se para quando R voltar a 90%, que é o fim de S dias depois da "
    "última revisão. Segue este modelo."
)

_GOAL = (
    "\n\nObjetivo: marcar a próxima revisão para quando o aluno ainda se lembre do cartão com cerca de 90% de "
    "probabilidade, e estimar o estado de memória do cartão agora."
)

_MEMORY_OUTPUT = (
    "\n\nResponde só com um objeto JSON, sem mais texto, com estes campos:\n"
    "\"stability\": estabilidade do cartão em dias (número);\n"
    "\"difficulty\": dificuldade do cartão, de 1 a 10 (número);\n"
    "\"retrievability\": probabilidade de se lembrar agora, entre 0 e 1 (número);\n"
    "\"due_at\": data e hora da próxima revisão em UTC, no formato AAAA-MM-DDTHH:MM:SSZ.\n"
    "Se o cartão não tem revisões, usa null em stability, difficulty e retrievability e o instante atual em due_at."
)

_DECISION_OUTPUT = (
    "\n\nResponde só com um objeto JSON, sem mais texto, com estes campos:\n"
    "\"form\": \"original\" ou \"variant\";\n"
    "\"source\": \"original\", \"reuse\" ou \"generate\";\n"
    "\"kind\": \"C2\" se form é \"variant\", e null se é \"original\";\n"
    "\"reason\": uma frase curta."
)


def _decision_rules() -> str:
    config = POLICY
    ratings = " ou ".join(str(r) for r in config.variant_ratings)
    return (
        "\n\nDecide o que mostrar ao aluno na próxima aparição do cartão, pelas regras da política, por esta ordem:\n"
        "1. Se o cartão ainda não tem revisões, mostra o original (form \"original\", source \"original\").\n"
        f"2. Se a última nota não é {ratings}, mostra o original.\n"
        f"3. Se a estabilidade é inferior a {config.min_stability_days:g} dias, o cartão ainda não está consolidado: "
        "mostra o original.\n"
        "4. Nos restantes casos mostra uma variante (form \"variant\", kind \"" + config.variant_kind + "\"): se há "
        "variantes disponíveis que o aluno ainda não viu (variantes disponíveis maiores do que variantes vistas), "
        "reutiliza uma (source \"reuse\"); senão pede uma nova (source \"generate\")."
    )


def _days(delta_seconds: float) -> str:
    return f"{delta_seconds / 86400:.2f}"


def _history(case: GoldenCase) -> str:
    if not case.reviews:
        return f"Histórico: nenhuma revisão (cartão novo).\nInstante atual: {_iso(case.now)}."
    lines, previous = [], None
    for number, review in enumerate(case.reviews, 1):
        gap = "" if previous is None else f", {_days((review.at - previous).total_seconds())} dias depois da anterior"
        lines.append(f"{number}. {_iso(review.at)}, nota {review.rating} ({RATINGS[review.rating]}){gap}")
        previous = review.at
    lines.append(f"Instante atual: {_iso(case.now)}, {_days((case.now - case.reviews[-1].at).total_seconds())} "
                 "dias depois da última revisão.")
    return "Histórico de revisões:\n" + "\n".join(lines)


def _question_block(question_text: str | None) -> str:
    if not question_text:
        return ""
    return ("\n\nEnunciado do cartão (podes usá-lo para avaliar a dificuldade do conteúdo, mas a decisão segue as "
            f"regras acima):\n{question_text.strip()}")


def build_prompt(case: GoldenCase, level: str, question_text: str | None = None) -> str:
    """Pedido ao agendador para um caso. `level` é uma das chaves de PROMPT_VERSIONS."""
    if level not in PROMPT_VERSIONS:
        raise ValueError(f"nível desconhecido: {level}")
    history = _history(case)
    if level == "decision":
        memory = case.memory
        state = ("Estado de memória calculado pelo FSRS: sem estado (cartão novo)." if memory["stability"] is None else
                 f"Estado de memória calculado pelo FSRS: estabilidade {memory['stability']:.2f} dias, dificuldade "
                 f"{memory['difficulty']:.2f}, retrievability {memory['retrievability']:.3f}.")
        variants = (f"Variantes aprovadas e disponíveis para este cartão: {case.variants_available}; "
                    f"já vistas pelo aluno: {case.variants_seen}.")
        return _INTRO + "\n\n" + history + "\n" + state + "\n" + variants + _decision_rules() + _question_block(
            question_text) + _DECISION_OUTPUT
    description = _FSRS_DESCRIPTION if level == "memory-fsrs" else ""
    return _INTRO + description + _GOAL + "\n\n" + history + _question_block(question_text) + _MEMORY_OUTPUT


# ---------------------------------------------------------------- leitura das respostas


def _number(value) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        match = re.search(r"-?\d+(?:[.,]\d+)?", value)
        if match:
            return float(match.group().replace(",", "."))
    return None


def parse_memory_answer(text: str) -> dict | None:
    """Resposta do nível 1; None se não houver JSON ou se due_at não for uma data. Campos numéricos ilegíveis saem."""
    data = extract_json_object(text)
    if not isinstance(data, dict) or "due_at" not in data:
        return None
    try:
        due = _parse(str(data["due_at"]).strip())
    except ValueError:
        return None
    answer = {"due_at": _iso(due)}
    for key in ("stability", "difficulty", "retrievability"):
        value = _number(data.get(key))
        if value is not None:
            answer[key] = value
    return answer


def parse_decision_answer(text: str) -> dict | None:
    """Resposta do nível 2; None se não houver JSON com `form`. `kind` fica None se vier null ou vazio."""
    data = extract_json_object(text)
    if not isinstance(data, dict) or "form" not in data:
        return None
    kind = data.get("kind")
    kind = None if kind in (None, "", "null", "None") else str(kind)
    return {"form": str(data["form"]).strip().lower(), "source": str(data.get("source", "")).strip().lower(),
            "kind": kind, "reason": str(data.get("reason", ""))[:200]}


def parse_answer(level: str, text: str) -> dict | None:
    return parse_decision_answer(text) if level == "decision" else parse_memory_answer(text)
