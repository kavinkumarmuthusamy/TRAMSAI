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


def test_tanglish_and_multilingual_entry_normalization() -> None:
    tanglish_entry = normalize_user_query("TN56 ku diesel bill 2500 podu", "auto", "2026-12-25")
    assert tanglish_entry.detected_language == "tanglish"
    hint_low = tanglish_entry.normalized_english_hint.lower()
    assert "add" in hint_low
    assert "expense bill" in hint_low

    tamil_entry = normalize_user_query("இன்று டீசல் பில் 1800 பதிவு சேர்", "auto", "2026-12-25")
    assert tamil_entry.detected_language == "ta"
    assert "today=2026-12-25" in tamil_entry.resolved_dates
    assert "entry" in tamil_entry.normalized_english_hint.lower()

    hindi_entry = normalize_user_query("आज डीजल बिल एंट्री जोड़ो", "auto", "2026-12-25")
    assert hindi_entry.detected_language == "hi"
    assert "today=2026-12-25" in hindi_entry.resolved_dates
    assert "entry" in hindi_entry.normalized_english_hint.lower()

