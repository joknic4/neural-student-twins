"""Simulirani učenik: stanje znanja, izbor grešaka, strategija i šum.

Učenik se pravi jednom i njegove osobine važe za sve njegove zadatke. U v1
je potpuno dosledan: uvek koristi svoju grešku i nikad ne pravi slučajnu
grešku. Šum postoji kao struktura (NoNoise), da bi se u v2 uključio samo
promenom configa.
"""
from dataclasses import dataclass, field

from .bugs import BUGS_BY_SKILL
from .skills import SKILLS, STATE_IDS, STATE_SKILLS
from .solver import solve_consistent


class NoiseModel:
    """Interfejs šuma: poziva se posle svakog koraka rešavanja."""

    name = "base"

    def apply(self, step, state, rng):
        """Vraća (možda izmenjeno stanje, da li je došlo do omaške)."""
        raise NotImplementedError

    def omit(self, rng):
        """Da li učenik preskače ceo zadatak."""
        return False


class NoNoise(NoiseModel):
    """v1: šum isključen, stanje se ne menja."""

    name = "none"

    def apply(self, step, state, rng):
        return state, False


def make_noise(noise_config):
    """Pravi model šuma iz configa. U v1 postoji samo 'none'."""
    kind = (noise_config or {}).get("type", "none")
    if kind == "none":
        return NoNoise()
    raise NotImplementedError(f"šum '{kind}' nije deo verzije v1")


@dataclass
class Student:
    student_id: str
    state_id: str
    skills: frozenset
    bug_choice: dict
    strategy: str = "B"
    consistency: float = 1.0
    slip: float = 0.0
    omit: float = 0.0
    noise: NoiseModel = field(default_factory=NoNoise)


def choose_bugs(skills, rng):
    """Za svaku veštinu koja fali, jedna greška iz kataloga (uniformno)."""
    choice = {}
    for skill in SKILLS:
        if skill not in skills:
            options = BUGS_BY_SKILL[skill]
            choice[skill] = options[int(rng.integers(len(options)))].id
    return choice


def students_per_state(config):
    """Broj učenika za svako stanje.

    Podrazumevano `students_per_state`. Ako config ima `students_per_state_by_skill`
    (lista parova [veština, broj]), stanje dobija broj iz prvog para čiju veštinu ima.
    """
    rules = config.get("students_per_state_by_skill") or []
    counts = {}
    for state_id in STATE_IDS:
        skills = STATE_SKILLS[state_id]
        counts[state_id] = next((int(n) for skill, n in rules if skill in skills),
                                config["students_per_state"])
    return counts


def make_students(config, rng):
    """Simulirani učenici za svih 26 stanja (broj po stanju iz students_per_state)."""
    noise_config = config.get("noise", {})
    noise = make_noise(noise_config)
    counts = students_per_state(config)
    students = []
    for state_id in STATE_IDS:
        skills = STATE_SKILLS[state_id]
        for _ in range(counts[state_id]):
            students.append(Student(
                student_id=f"st{len(students) + 1:05d}",
                state_id=state_id,
                skills=skills,
                bug_choice=choose_bugs(skills, rng),
                strategy=config.get("strategy", "B"),
                consistency=float(noise_config.get("consistency", 1.0)),
                slip=float(noise_config.get("slip", 0.0)),
                omit=float(noise_config.get("omit", 0.0)),
                noise=noise,
            ))
    return students


def assign_tasks(train_by_family, count, rng, hard_families=None):
    """`count` zadataka iz train dela, ravnomerno po familijama, bez ponavljanja.

    Višak (kad se count ne deli ravnomerno) ide nasumičnim familijama, a ako je zadat
    `hard_families`, prvo teškim familijama, redom.
    """
    families = sorted(train_by_family)
    base, extra = divmod(count, len(families))
    if hard_families:
        hard = [f for f in hard_families if f in train_by_family]
        bonus = set(hard[:extra])
        rest = [f for f in families if f not in bonus]
        if extra > len(bonus):
            bonus |= set(rng.choice(rest, size=extra - len(bonus), replace=False))
    else:
        bonus = set(rng.choice(families, size=extra, replace=False)) if extra else set()
    chosen = []
    for family in families:
        pool = train_by_family[family]
        k = min(base + (family in bonus), len(pool))
        picked = rng.choice(len(pool), size=k, replace=False)
        chosen.extend(pool[i] for i in sorted(picked))
    return chosen


def respond(task, student, rng=None):
    """Odgovor učenika na zadatak (računa ga rešavač, nikad model)."""
    return solve_consistent(task, student.skills, student.bug_choice,
                            student.strategy, student.noise, rng)
