"""Skill name normalisation and counting."""

import re
from collections import Counter
from collections.abc import Iterable

from scout.schemas import PostingSkills

ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "ms excel": "Excel",
    "excel": "Excel",
    "advanced excel": "Excel",
    "power bi": "Power BI",
    "powerbi": "Power BI",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "py": "Python",
    "python": "Python",
    "sql": "SQL",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "tableau": "Tableau",
    "react": "React",
    "react.js": "React",
    "reactjs": "React",
    "node": "Node.js",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "data analysis": "Data Analysis",
    "data analytics": "Data Analysis",
    "analytics": "Data Analysis",
    "ms sql": "SQL Server",
    "sql server": "SQL Server",
    "ai": "AI",
    "artificial intelligence": "AI",
}


def normalize_skill(name: str) -> str | None:
    """Return the display name for a skill, or None if it is empty or 1 character."""
    collapsed = " ".join(name.split())
    if collapsed.lower() in ALIASES:
        return ALIASES[collapsed.lower()]
    titled = " ".join(w if w.isupper() else w[:1].upper() + w[1:].lower() for w in collapsed.split())
    return titled if len(titled) > 1 else None


def count_skills(skill_batches: Iterable[PostingSkills], posting_ids: Iterable[str]) -> list[dict]:
    """Count postings per skill (once per posting), only for posting_ids; most common first."""
    allowed = set(posting_ids)
    per_posting: dict[str, set[str]] = {}
    for item in skill_batches:
        if item.posting_id not in allowed:
            continue
        names = {n for n in (normalize_skill(s) for s in item.skills) if n}
        per_posting.setdefault(item.posting_id, set()).update(names)

    counts = Counter(skill for names in per_posting.values() for skill in names)
    total = len(allowed)
    return [
        {"skill": skill, "postings": n, "share": round(n / total, 3) if total else 0.0}
        for skill, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]


# Word forms treated as one stem when checking whether a skill restates the role.
_STEMS: dict[str, str] = {
    "analyst": "analy",
    "analysis": "analy",
    "analytics": "analy",
    "engineer": "engineer",
    "engineering": "engineer",
    "developer": "develop",
    "development": "develop",
    "designer": "design",
    "design": "design",
    "manager": "manage",
    "management": "manage",
}


def _stems(text: str) -> set[str]:
    """Lowercase word stems of text."""
    return {_STEMS.get(word, word) for word in re.findall(r"[a-z0-9]+", text.lower())}


def restates_role(skill: str, role: str | None) -> bool:
    """True if every stem of the skill is a stem of the role (e.g. "Data Analysis" for "Data Analyst")."""
    if not role:
        return False
    skill_stems = _stems(skill)
    return bool(skill_stems) and skill_stems <= _stems(role)
