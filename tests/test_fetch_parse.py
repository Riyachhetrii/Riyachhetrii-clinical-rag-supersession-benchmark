from src.uspstf_fetch import extract_summary, find_archived_url, is_archived, validate_event

CURRENT = """<html><head><title>Recommendation: Breast Cancer: Screening</title></head><body>
<h1>Breast Cancer: Screening</h1><h2>Recommendation Summary</h2>
<table><tr><th>Population</th><th>Recommendation</th><th>Grade</th></tr>
<tr><td>Women aged 40 to 74 years</td><td>The USPSTF recommends biennial screening mammography for women aged 40 to 74 years.</td><td>B</td></tr>
<tr><td>Women 75 years or older</td><td>The current evidence is insufficient.</td><td>I</td></tr></table>
<table><tr><th>Archived Versions</th></tr><tr><td>
<a href="/uspstf/recommendation/breast-cancer-screening-2016">Breast Cancer: Screening (January 2016)</a>
<a href="/uspstf/recommendation/breast-cancer-screening-2009">Breast Cancer: Screening (2009)</a></td></tr></table>
</body></html>"""
ARCHIVED = """<html><head><title>Archived: Breast Cancer: Screening</title></head><body>
<h1>Archived: Breast Cancer: Screening</h1><p>This Recommendation is out of date</p>
<table><tr><td>Population</td><td>Recommendation</td><td>Grade</td></tr>
<tr><td>Women aged 50 to 74 years</td><td>The USPSTF recommends biennial screening mammography for women aged 50 to 74 years.</td><td>B</td></tr></table></body></html>"""
BASE = "https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/breast-cancer-screening"


def test_extract_summary_rows_verbatim():
    text, method = extract_summary(CURRENT)
    assert method == "summary_table"
    assert text.startswith("Women aged 40 to 74 years: The USPSTF recommends biennial screening "
                           "mammography for women aged 40 to 74 years. (Grade B)")
    assert "(Grade I)" in text


def test_header_row_in_td_cells_also_works():
    text, method = extract_summary(ARCHIVED)
    assert method == "summary_table" and "50 to 74" in text


def test_archived_flag():
    assert is_archived(ARCHIVED) and not is_archived(CURRENT)


def test_find_archived_url_by_year():
    assert find_archived_url(CURRENT, BASE, 2016).endswith("breast-cancer-screening-2016")
    assert find_archived_url(CURRENT, BASE, 2009).endswith("breast-cancer-screening-2009")
    assert find_archived_url(CURRENT, BASE, 1999) is None


def test_validation_catches_wrong_version():
    spec = {"content_changed": True, "newer_must_contain": ["40 to 74"],
            "older_must_contain": ["50 to 74"], "older_must_not_contain": ["40 to 74"]}
    good = {"newer_text": extract_summary(CURRENT)[0], "older_text": extract_summary(ARCHIVED)[0],
            "newer_is_archived": False, "older_is_archived": True, "errors": []}
    assert validate_event(good, spec)["validation_passed"]
    bad = dict(good, older_text=good["newer_text"])
    assert not validate_event(bad, spec)["validation_passed"]
