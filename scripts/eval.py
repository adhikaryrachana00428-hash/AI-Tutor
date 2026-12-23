"""python -m scripts.eval Sound.pdf  (prints scores for threshold tuning and accuracy)"""
import json
import sys
from app import ingest, llm, rag

chunks = ingest.chunk_pages(ingest.extract_pages(sys.argv[1]))
vectors = llm.embed([c["text"] for c in chunks])
images = rag.load_images()
iv = rag.image_vectors(images)
gold = json.load(open("tests/golden.json"))
good_answer = good_image = image_total = 0
for g in gold:
    r = rag.answer(g["q"], chunks, vectors)
    img = rag.pick_image(g["q"], r, images, iv)
    iid = img and img["id"]
    if g["expect_refusal"]:
        ok = not r["grounded"]
    else:
        ok = r["grounded"] and any(w in r["answer"].lower() for w in g["expect_words"])
    good_answer += ok
    if "expect_image" in g:
        image_total += 1
        good_image += iid == g["expect_image"]
    raw = float((vectors @ llm.embed([g["q"]], "search_query")[0]).max())
    print(f"{g['q'][:50]:50} top={raw:.2f} answer={'OK' if ok else 'CHECK'} image={iid}")
print(f"chunks {len(chunks)} | answers {good_answer}/{len(gold)} | images {good_image}/{image_total}")
