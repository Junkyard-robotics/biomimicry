from pathlib import Path

from biomimicry import privacy

ROOT = Path(__file__).resolve().parents[1]


def test_repository_is_clean():
    assert privacy.scan(ROOT) == []


def test_planted_fixture_is_caught():
    hits = [
        h for h in privacy.scan(ROOT, include_fixture=True) if h["file"].startswith(privacy.FIXTURE)
    ]
    assert {h["what"] for h in hits} == {"private word", "path into the private repository"}
    assert len(hits) == 4


def test_words_match_whole_words_only():
    assert privacy.scan_text("the exploit of a strategic deployment") == []
    assert privacy.scan_text("no private repository path in docs/method.md") == []
