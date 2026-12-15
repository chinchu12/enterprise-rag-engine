from retriever import search_documents

def test_password_search():
    result = search_documents("password")
    assert result == ["IT-201"]

def test_case_insensitive_search():
    result = search_documents("PASSWORD")
    assert result == ["IT-201"]

def test_no_matching_document():
    result = search_documents("elephant")
    assert result == []