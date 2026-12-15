
# Our small company document library
DOCUMENTS = {
    "HR-101": "Employees receive 25 days of annual leave.",
    "IT-201": "Employees can reset their password using the IT portal.",
    "OPS-301": "P1 incidents must be acknowledged within 15 minutes."
}


def search_documents(query):
    results = []

    for doc_id, text in DOCUMENTS.items():
        if query.lower() in text.lower():
            results.append(doc_id)

    return results


# Test our search

if __name__ == "__main__":
    question = "password"

    print("User question:", question)
    print("Matching documents:", search_documents(question))
