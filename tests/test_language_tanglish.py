from app.language.normalizer import normalize_user_query


def test_tanglish_query_normalization_and_relative_yesterday() -> None:
    analysis = normalize_user_query("Nethu vehicle expense evlo?", "auto", "2026-12-24")
    assert analysis.detected_language == "tanglish"
    assert "yesterday=2026-12-23" in analysis.resolved_dates
    assert "yesterday" in analysis.normalized_english_hint.lower()
    assert "vehicle" in analysis.normalized_english_hint.lower()
    assert "expense" in analysis.normalized_english_hint.lower()


def test_tamil_unicode_detection() -> None:
    analysis = normalize_user_query("நேற்று டீசல் செலவு எவ்வளவு?", "auto", "2026-12-24")
    assert analysis.detected_language == "ta"
    assert "yesterday=2026-12-23" in analysis.resolved_dates


def test_hindi_unicode_detection() -> None:
    analysis = normalize_user_query("कल डीजल खर्च कितना था?", "auto", "2026-12-24")
    assert analysis.detected_language == "hi"
    assert "yesterday=2026-12-23" in analysis.resolved_dates
