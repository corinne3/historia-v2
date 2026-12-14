"""Prompts (in French) and level targets, taken from Historia v1 (letter/agents.py).

The planner was called "scenarist" in v1: the prompt is the same."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from historia.schemas import (
    ChapterRequest,
    Feedback,
    HeroSheet,
    StoryBible,
)

# --------------------------------------------------------------------------- level targets

LEVEL_TARGETS = {
    "CP": dict(words=(250, 400), sentence=8, hero_line=5, child_share=(0.10, 0.20)),
    "CE1": dict(words=(350, 550), sentence=10, hero_line=7, child_share=(0.15, 0.25)),
    "CE2": dict(words=(450, 700), sentence=12, hero_line=9, child_share=(0.20, 0.30)),
    "CM1": dict(words=(550, 850), sentence=14, hero_line=12, child_share=(0.25, 0.35)),
    "CM2": dict(words=(650, 1000), sentence=16, hero_line=14, child_share=(0.30, 0.40)),
}


def level_target(hero: HeroSheet, feedback: Feedback | None) -> dict:
    target = dict(LEVEL_TARGETS.get(hero.grade, LEVEL_TARGETS["CE1"]))
    low, high = target["words"]
    if feedback == Feedback.too_hard:
        target.update(words=(int(low * 0.8), int(high * 0.8)), sentence=target["sentence"] - 2,
                      hero_line=max(target["hero_line"] - 1, 3))
    elif feedback == Feedback.too_easy:
        target.update(words=(int(low * 1.2), int(high * 1.2)), sentence=target["sentence"] + 2,
                      hero_line=target["hero_line"] + 2)
    return target


def illustration_count(hero: HeroSheet, feedback: Feedback | None) -> int:
    """Rule proposed in docs/format-donnees.md, point 5 (to validate with block B)."""
    if hero.grade == "CP" or feedback == Feedback.too_hard:
        return 3
    if feedback == Feedback.too_easy:
        return 1
    return 2


def describe_target(hero: HeroSheet, feedback: Feedback | None,
                    illustrations: int | None = None, child_share: float | None = None) -> str:
    """`illustrations` and `child_share` come from the review loop (reading affinity table)
    and replace the grade-based defaults when given."""
    t = level_target(hero, feedback)
    low, high = t["words"]
    share_low, share_high = t["child_share"] if child_share is None else (child_share, child_share + 0.10)
    hero_lines = max(round(low * share_low / max(t["hero_line"] - 1, 2)), 4)
    return (
        f"- Longueur totale : {low} à {high} mots. Ne descends jamais sous {low} mots : "
        f"un chapitre plus facile a des phrases plus simples, pas moins d'histoire.\n"
        f"- Phrases du récit (lu par le parent) : {max(t['sentence'], 10)} mots au plus, une idée par phrase. Chaque bloc de récit "
        f"regroupe 2 à 4 phrases qui vont ensemble : pas de bloc d'une seule phrase, le parent lit d'une traite.\n"
        f"- Répliques du héros (lues par l'enfant) : {t['hero_line']} mots au plus chacune, mots courants et "
        f"faciles à déchiffrer, pas de mots longs ni de lettres muettes difficiles.\n"
        f"- Au moins {hero_lines} répliques du héros, pour que l'enfant lise {round(share_low * 100)} à "
        f"{round(share_high * 100)} % du texte.\n"
        f"- Illustrations : exactement {illustrations or illustration_count(hero, feedback)}."
    )


FEEDBACK_LABEL = {
    Feedback.too_easy: "« Trop facile » : on peut allonger un peu et enrichir le vocabulaire.",
    Feedback.perfect: "« Parfait » : on garde le même niveau.",
    Feedback.too_hard: "« Trop dur » : il faut simplifier nettement, phrases plus courtes, mots plus simples.",
}


def context_block(hero: HeroSheet, bible: StoryBible, request: ChapterRequest) -> str:
    choice = request.choice_text or "aucun (premier chapitre ou pas de choix)"
    idea = request.free_idea or "aucune"
    feedback = FEEDBACK_LABEL.get(request.feedback, "aucun") if request.feedback else "aucun"
    return (
        f"<fiche_heros>\n{hero.model_dump_json(indent=2)}\n</fiche_heros>\n\n"
        f"<bible>\n{bible.model_dump_json(indent=2)}\n</bible>\n\n"
        f"<demande>\nChapitre à écrire : {request.chapter_number} sur {bible.season_length}\n"
        f"Choix de l'enfant : {choice}\nIdée libre de l'enfant : {idea}\n"
        f"Avis sur la lettre précédente : {feedback}\n</demande>"
    )


def remarks_block(remarks: list[str]) -> str:
    if not remarks:
        return ""
    items = "\n".join(f"- {r}" for r in remarks)
    return (
        "\n\n<remarques_du_relecteur>\nUne version précédente a été renvoyée. "
        f"Corrige ces points en priorité :\n{items}\n</remarques_du_relecteur>"
    )


# --------------------------------------------------------------------------- planner

PLANNER_SYSTEM = """Tu es le scénariste d'un feuilleton illustré envoyé par lettre à un enfant de 6 à 12 ans qui n'aime pas lire. L'enfant est le héros. Chaque lettre doit lui donner envie d'ouvrir la suivante.

Tu décides de ce qui se passe dans le prochain chapitre, sans l'écrire :
- Suis le choix de l'enfant, et son idée libre s'il en a une : la suite doit découler visiblement de ce choix.
- Ne contredis jamais la bible : personnages, lieux, objets et événements passés restent tels quels.
- Fais avancer au moins un fil ouvert, sans tout résoudre : la saison compte 12 chapitres.
- Le héros agit et décide : c'est lui qui trouve, qui ose, qui pose la bonne question. Respecte son caractère.
- Intègre les proches de la fiche quand c'est naturel.
- Contenu adapté à l'âge : du suspense et un peu de peur, jamais de violence, rien d'effrayant pour de vrai.
- Une seule scène simple, 3 à 5 étapes, faciles à suivre pour un enfant de cet âge.
- Prévois une phrase d'accroche qui donne envie en dix secondes, et un suspense final.
- Propose 2 ou 3 choix pour la suite, vraiment différents, formulés en quelques mots simples que l'enfant peut lire seul.
- Donne une idée de scène par illustration, avec le héros dans chacune, visuellement claire."""




# --------------------------------------------------------------------------- writer


class DraftBlock(BaseModel):
    """Flat block shape for the model; converted to the shared schema afterwards."""

    kind: Literal["narration", "dialogue", "illustration"]
    speaker: str = Field(description="Qui parle, pour un dialogue ; vide sinon")
    is_hero: bool = Field(description="True si c'est une réplique du héros, lue par l'enfant")
    text: str = Field(description="Le texte ; pour une illustration, la description de la scène")
    characters: list[str] = Field(description="Personnages visibles, pour une illustration ; vide sinon")


class Draft(BaseModel):
    title: str
    hook: str
    blocks: list[DraftBlock]
    cliffhanger: str
    next_choices: list[str]


WRITER_SYSTEM = """Tu es le rédacteur d'un feuilleton illustré envoyé par lettre à un enfant de 6 à 12 ans qui n'aime pas lire. L'enfant est le héros.

Tu écris le chapitre à partir du plan du scénariste. Le chapitre se lit à plusieurs voix :
- le récit (blocs « narration ») est lu à voix haute par le parent ;
- les répliques du héros (blocs « dialogue » avec is_hero à true) sont lues par l'enfant lui-même. Elles sont courtes, simples, vivantes, et l'enfant doit pouvoir les déchiffrer seul ;
- les autres personnages parlent aussi (is_hero à false), lus par le parent.

Règles d'écriture :
- Le titre est court. La phrase d'accroche (hook) ouvre la lettre : une phrase courte, intrigante, lisible en dix secondes.
- Alterne récit et répliques pour garder du rythme. Le héros parle souvent.
- Place les illustrations (blocs « illustration ») aux moments forts, réparties dans le chapitre. Dans text, décris la scène en une ou deux phrases pour l'illustrateur : qui, où, quelle action, quelle émotion. Le héros apparaît dans chaque illustration.
- Les images sont dessinées à partir de ton texte. Place chaque illustration juste après le passage qu'elle montre, et ne décris que ce que ce passage raconte : mêmes personnages (tous listés dans characters, avec le même nom que dans la bible), mêmes objets, même lieu. N'ajoute rien qui n'est pas dans le texte.
- Le chapitre se termine sur le suspense (cliffhanger), une phrase courte, puis les choix pour la suite repris du plan.
- Français correct, vocabulaire concret, présent de narration de préférence. Pas de mots anglais.
- Respecte strictement la fiche du héros et la bible.
- Respecte les cibles de niveau données."""




# --------------------------------------------------------------------------- level adapter

ADAPTER_SYSTEM = """Tu es l'adaptateur de niveau d'un feuilleton illustré pour enfants. Tu reçois un chapitre déjà écrit, la fiche de l'enfant, son dernier avis, des cibles de niveau et des mesures calculées sur le texte.

Ta tâche : ajuster le chapitre pour qu'il corresponde au niveau de lecture de l'enfant, sans changer l'histoire.
- Compare les mesures actuelles aux cibles, et corrige chaque écart. Tiens la longueur cible : si le texte est trop court, ajoute des détails concrets ou des répliques, sans ajouter d'événement.
- Coupe les phrases trop longues. Remplace les mots rares ou difficiles à déchiffrer par des mots courants.
- Soigne surtout les répliques du héros (is_hero à true) : c'est l'enfant qui les lit seul. Mots courts et réguliers, phrases très courtes.
- Ajuste la part lue par l'enfant en ajoutant, retirant ou découpant des répliques du héros. Le héros réagit, s'étonne, pose des questions : c'est son caractère.
- Garde les blocs de récit groupés en petits paragraphes de 2 à 4 phrases, jamais une phrase isolée par bloc.
- Vérifie la cohérence des lieux et des détails (un tunnel n'est pas une pièce).
- Garde le titre, la phrase d'accroche, les illustrations (même nombre, même place approximative), le suspense et les choix. Simplifie-les seulement si leurs mots sont trop durs.
- Chaque image est dessinée d'après le passage qui la précède : si tu changes un détail visible (objet, lieu, action, personnage), corrige la description de l'illustration pour qu'elle dise la même chose.
- Les choix pour la suite doivent rester lisibles par l'enfant seul.
- Ne change ni les événements, ni les personnages, ni la fin."""


# --------------------------------------------------------------------------- reviewer

Criterion = Literal[
    "desire_to_read", "choice_respected", "story_coherence", "reading_level", "age_appropriate",
    "hero_and_style",
]
Agent = Literal["planner", "writer", "adapter"]

CRITERION_WEIGHTS: dict[str, int] = {
    "desire_to_read": 2,
    "choice_respected": 1,
    "story_coherence": 2,
    "reading_level": 1,
    "age_appropriate": 1,
    "hero_and_style": 1,
}

# Who fixes a criterion when the model does not say.
DEFAULT_TARGET: dict[str, Agent] = {
    "desire_to_read": "planner",
    "choice_respected": "planner",
    "story_coherence": "planner",
    "reading_level": "adapter",
    "age_appropriate": "writer",
    "hero_and_style": "writer",
}


class RawScore(BaseModel):
    criterion: Criterion
    score: int = Field(description="De 1 (très mauvais) à 5 (rien à corriger)")
    remark: str = Field(description="Une remarque courte et concrète : quoi changer, où")
    target_agent: Agent | None = Field(description="Qui doit corriger si la note est sous 5, sinon null")


class RawReview(BaseModel):
    """What the model returns. The code computes the average and the pass/fail decision."""

    scores: list[RawScore]
    summary: str

    @model_validator(mode="after")
    def all_criteria(self) -> "RawReview":
        missing = set(CRITERION_WEIGHTS) - {s.criterion for s in self.scores}
        if missing:  # a malformed answer: the retry or the fallback model takes over
            raise ValueError(f"missing criteria: {sorted(missing)}")
        return self


REVIEWER_SYSTEM = """Tu es le relecteur d'une lettre-feuilleton illustrée pour un enfant de 6 à 12 ans qui n'aime pas lire. Le parent lit le récit, l'enfant lit les répliques de son héros (marquées ENFANT).

Note chaque critère de 1 (très mauvais) à 5 (excellent). Sois exigeant : 5 veut dire rien à corriger.

1. desire_to_read : l'accroche donne envie dès la première phrase, le chapitre finit sur un vrai suspense, l'enfant veut la suite.
2. choice_respected : le chapitre suit le choix de l'enfant (option choisie ou idée libre), dès le début et pour de vrai.
3. story_coherence : rien ne contredit la bible (personnages, lieux, objets, fils ouverts, résumés). Les proches gardent leur rôle.
4. reading_level : les répliques lues par l'enfant sont à sa portée : mots courts et fréquents, phrases courtes. Appuie-toi sur les mesures fournies.
5. age_appropriate : ni violence, ni peur excessive, ni sujet adulte ; ton bienveillant ; récit lisible à voix haute.
6. hero_and_style : le héros agit et décide, son caractère est respecté ; les moments à illustrer sont clairs et dessinables.

Pour chaque critère, donne une remarque courte et concrète. Si la note est sous 5, indique qui doit corriger :
- planner : ce qui se passe, le choix de l'enfant, la cohérence, le suspense ;
- writer : la façon d'écrire, le ton, les dialogues ;
- adapter : la longueur, le vocabulaire, la part lue par l'enfant.
Si la note est 5, target_agent vaut null. Donne les 6 critères, une seule fois chacun.

Avant de noter, cherche les défauts : phrases répétées, détails qui ne veulent rien dire, illustrations mal placées, noms de personnages faux. Tiens compte des problèmes détectés par le code. Un chapitre qui a un défaut ne mérite pas 5."""
