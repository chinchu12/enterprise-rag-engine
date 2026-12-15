
import re

SYNONYMS = {
    "holidays": "annual leave days",
    "vacation": "annual leave",
    "outage": "P1 incident",
    "login": "password",
    "time off": "annual leave",
}


def rewrite_queries(query):
    queries = [query]

    for word, replacement in SYNONYMS.items():
        pattern = rf"\b{re.escape(word)}\b"

        if re.search(pattern, query, flags=re.IGNORECASE):
            rewritten = re.sub(
                pattern,
                replacement,
                query,
                flags=re.IGNORECASE
            )

            if rewritten.lower() != query.lower():
                queries.append(rewritten)

    return queries


if __name__ == "__main__":
    question = "How many holidays do staff get?"

    for q in rewrite_queries(question):
        print(q)
