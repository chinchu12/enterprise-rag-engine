from retriever import search_documents

test_cases = [
    ("password", "IT-201"),
    ("annual leave", "HR-101"),
    ("P1", "OPS-301"),
    ("How many holidays do staff get?", "HR-101")
]


correct = 0

for question, expected_id in test_cases:

    results = search_documents(question)

    if expected_id in results:
        print("PASS:", question)
        correct += 1
    else:
        print("FAIL:", question)

# Calculate retrieval hit rate
total = len(test_cases)

hit_rate = correct / total

print("Correct:", correct)
print("Total:", total)
print(f"Hit Rate: {hit_rate:.0%}")