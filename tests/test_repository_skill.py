"""Guard the repository skill's public identity and checkout-relative links."""

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CARD = ROOT / ".codex" / "skills" / "agent-k-integrity" / "SKILL.md"


def test_repository_skill_name_matches_directory():
    lines = CARD.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "---"
    frontmatter = lines[1 : lines.index("---", 1)]
    assert f"name: {CARD.parent.name}" in frontmatter
    assert any(re.fullmatch(r"description: \S.{0,1023}", line) for line in frontmatter)


def test_repository_skill_links_resolve():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"]({CARD.relative_to(ROOT).as_posix()})" in readme

    links = re.findall(r"\]\(([^)]+)\)", CARD.read_text(encoding="utf-8"))
    targets = {(CARD.parent / link).resolve() for link in links if "://" not in link}
    baseline = ROOT / "examples" / "k_baseline"
    assert {baseline / "README.md", baseline / "run.py"} <= targets
    assert all(path.is_relative_to(ROOT) and path.is_file() for path in targets)
