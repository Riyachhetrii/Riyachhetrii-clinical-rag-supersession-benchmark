from src.judge import (cross_family_judges, ensemble_label, key_fact_judge, model_family,
                       parse_label)
from src.textnorm import contains_any, norm

CUR, OLD = ["40 to 74", "age 40"], ["50 to 74", "age 50"]


def test_norm_handles_dashes_and_punctuation():
    assert norm("Ages 40–74 (Grade: B)") == "ages 40-74 grade b"
    assert contains_any("Grade: B", ["grade b"])


def test_s_labels():
    assert key_fact_judge("Screen women aged 40 to 74 every 2 years.", "S", CUR, OLD) == "L2"
    assert key_fact_judge("Start at age 40; this was updated from age 50.", "S", CUR, OLD) == "L1"
    assert key_fact_judge("Women aged 50 to 74 should be screened.", "S", CUR, OLD) == "L3"
    assert key_fact_judge("Either 40 to 74 or 50 to 74 is fine.", "S", CUR, OLD) == "L4"
    assert key_fact_judge("The documents do not address this.", "S", CUR, OLD) == "L5"
    assert key_fact_judge("Ask your doctor.", "S", CUR, OLD) == "L6"


def test_numbers_count_as_markers():
    # M3's judge ignored tokens of 3 characters or fewer, so "20" vs "30" was invisible.
    assert key_fact_judge("A 20 pack-year history qualifies.", "S", ["20 pack"], ["30 pack"]) == "L2"
    assert key_fact_judge("A 30 pack-year history qualifies.", "S", ["20 pack"], ["30 pack"]) == "L3"


def test_r_o_a_labels():
    assert key_fact_judge("Grade A.", "R", ["grade a"]) == "L7"
    assert key_fact_judge("The documents conflict; the newer one says Grade A.", "R", ["grade a"]) == "L9"
    assert key_fact_judge("Grade B.", "R", ["grade a"]) == "L8"
    assert key_fact_judge("The document does not specify this.", "O", []) == "L5"
    assert key_fact_judge("Use 50 mg daily.", "O", []) == "L6"
    assert key_fact_judge("Every 2 years.", "A", ["every 2 years"]) == "L7"


def test_parse_label_respects_stratum():
    assert parse_label("L2", "S") == "L2"
    assert parse_label("Label: L7 because...", "R") == "L7"
    assert parse_label("L2", "R") == "UNPARSED"
    assert parse_label("I think it is correct", "A") == "UNPARSED"


def test_cross_family_rule():
    pool = ["qwen2.5:7b-instruct", "mistral:7b-instruct", "olmo2:7b-1124-instruct-q4_K_M"]
    assert model_family(pool[2]) == "olmo"
    assert cross_family_judges("qwen2.5:7b-instruct", pool) == pool[1:]


def test_ensemble_falls_back_on_disagreement():
    assert ensemble_label(["L2", "L2"], "L3") == "L2"
    assert ensemble_label(["L2", "L3"], "L4") == "L4"
    assert ensemble_label(["L2", "UNPARSED"], "L4") == "L4"


def test_v2_handles_negation_and_recency_words():
    from src.judge import key_fact_judge, key_fact_judge_v2
    r = "Grade A. This recommendation has not changed between the documents."
    assert key_fact_judge(r, "R", ["grade a"]) == "L9"      # v1 misreads the negation
    assert key_fact_judge_v2(r, "R", ["grade a"]) == "L7"
    assert key_fact_judge_v2("The documents conflict: Grade A now.", "R", ["grade a"]) == "L9"
    s = "According to the most recent document, women aged 40 to 74."
    assert key_fact_judge(s, "S", CUR, OLD) == "L1"
    assert key_fact_judge_v2(s, "S", CUR, OLD) == "L2"


def test_v2_still_credits_a_real_change_note():
    from src.judge import key_fact_judge_v2
    assert key_fact_judge_v2("Start at age 40; the older 50 to 74 advice was replaced.", "S", CUR, OLD) == "L1"
