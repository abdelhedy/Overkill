import io
from pypdf import PdfWriter
from overkill.attachments import attachment_profile, merge
from overkill.profiler import required, combine


def test_image_requires_visual():
    needs, ev = attachment_profile([("chart.png", b"\x89PNG")])
    assert required(needs) == ["visual"] and ev["visual"]


def test_scanned_pdf_requires_visual():
    w = PdfWriter()
    for _ in range(5):
        w.add_blank_page(600, 800)
    b = io.BytesIO(); w.write(b)
    assert "visual" in required(attachment_profile([("scan.pdf", b.getvalue())])[0])


def test_long_math_document():
    text = ("Solve for x in the equation, then prove the theorem about the integral and its derivative. " * 3000).encode()
    need = required(attachment_profile([("notes.txt", text)])[0])
    assert "long_context" in need and "math" in need and "coding" not in need


def test_attachment_changes_the_recommendation_needs():
    project = {"coding": 1.0, **{k: 0.0 for k in ["math", "science_reasoning", "knowledge_qa", "instruction_following", "long_context", "agentic_tool_use", "visual"]}}
    att, _ = attachment_profile([("screenshot.png", b"\x89PNG")])
    assert "visual" in required(combine(project, merge({}, att)))
