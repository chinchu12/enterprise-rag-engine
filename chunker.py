
def chunk_pages(pages, filename, chunk_size=120, overlap=25):
    """Split PDF pages into overlapping word chunks."""

    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk settings")

    chunks = []
    step = chunk_size - overlap

    for page_number, text in enumerate(pages, start=1):
        words = text.split()

        for start in range(0, len(words), step):
            chunk_words = words[start:start + chunk_size]

            if not chunk_words:
                continue

            chunks.append({
                "id": f"{filename}-p{page_number}-c{len(chunks)}",
                "text": " ".join(chunk_words),
                "source": filename,
                "page": page_number
            })

            if start + chunk_size >= len(words):
                break

    return chunks
