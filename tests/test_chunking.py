from datascout.chunking import chunk_markdown, extract_title, split_sections

DOC = """# Title

Intro paragraph.

## Alpha

Alpha body one.

```python
# not a heading
x = 1
```

### Deep

Deep body.

## Beta

Beta body.
"""


def test_sections_follow_heading_hierarchy():
    paths = [p for p, _ in split_sections(DOC)]
    assert paths == ["Title", "Title > Alpha", "Title > Alpha > Deep", "Title > Beta"]


def test_code_fence_hash_is_not_a_heading():
    alpha = dict(split_sections(DOC))["Title > Alpha"]
    assert "# not a heading" in alpha


def test_extract_title():
    assert extract_title(DOC, "fallback") == "Title"
    assert extract_title("no headings here", "fallback") == "fallback"


def test_chunks_respect_max_chars_and_never_cross_headings():
    long_body = "\n\n".join(f"Sentence number {i} about kafka partitions and offsets." for i in range(60))
    text = f"# T\n\n## A\n\n{long_body}\n\n## B\n\nshort"
    chunks = chunk_markdown(text, max_chars=300, overlap=40)
    assert all(len(c.text) <= 300 + 40 + 5 for c in chunks)
    assert {c.section for c in chunks} == {"T > A", "T > B"}
    assert [c.ord for c in chunks] == list(range(len(chunks)))
    assert sum(1 for c in chunks if c.section == "T > A") > 1


def test_overlap_repeats_context_between_neighbors():
    body = "\n\n".join(f"para{i} " + "word " * 30 for i in range(10))
    chunks = chunk_markdown(f"# T\n\n{body}", max_chars=250, overlap=60)
    assert len(chunks) > 2
    # tail of chunk n should reappear at the start of chunk n+1
    tail_word = chunks[0].text.split()[-1]
    assert tail_word in chunks[1].text[:120]


def test_oversized_single_paragraph_is_split():
    chunks = chunk_markdown("# T\n\n" + "word " * 1000, max_chars=200, overlap=20)
    assert len(chunks) > 10
