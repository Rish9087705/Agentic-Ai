import config
from core.hardware import HardwareProfile
from loaders.file_loader import FileLoader, expand_inputs
from models import model_catalog


def test_loaders(tmp_path):
    (tmp_path / "a.txt").write_text("hello   world")
    (tmp_path / "b.md").write_text("# Title\n\nbody")
    (tmp_path / "c.html").write_text("<html><head><style>x{}</style></head><body><p>Hi</p><script>no</script></body></html>")
    (tmp_path / "d.csv").write_text("a,b\n1,2\n")
    loader = FileLoader()
    assert loader.load(tmp_path / "a.txt") == "hello world"
    assert loader.load(f"'{tmp_path / 'c.html'}'") == "Hi"
    assert "1, 2" in loader.load(tmp_path / "d.csv")
    files = expand_inputs([str(tmp_path)])
    assert {f.name for f in files} == {"a.txt", "b.md", "c.html", "d.csv"}
    assert [f.name for f in expand_inputs([str(tmp_path / "*.md")])] == ["b.md"]


def test_docx(tmp_path):
    from docx import Document

    d = Document()
    d.add_paragraph("Paragraph one")
    t = d.add_table(rows=1, cols=2)
    t.rows[0].cells[0].text, t.rows[0].cells[1].text = "A", "B"
    d.save(tmp_path / "x.docx")
    text = FileLoader().load(tmp_path / "x.docx")
    assert "Paragraph one" in text and "A | B" in text


def _hw(gpu="none", vram=0.0, ram=16.0, cores=8):
    return HardwareProfile("Linux", "x86_64", cores, cores * 2, ram, ram * 0.6, gpu, "GPU" if gpu != "none" else None,
                           vram, vram)


def test_plan_full_gpu_offload():
    p = model_catalog.plan(_hw("cuda", vram=4.0))
    assert p.spec.key in ("qwen3-4b", "gemma3-4b", "llama3.2-3b") and p.n_gpu_layers == -1 and p.n_ctx >= 2048
    p = model_catalog.plan(_hw("cuda", vram=12.0))
    assert p.spec.key == "llama3.1-8b" and p.n_gpu_layers == -1 and p.n_ctx == 8192
    p = model_catalog.plan(_hw("cuda", vram=3.0))
    assert p.spec.key in ("llama3.2-3b", "qwen2.5-1.5b") and p.n_gpu_layers == -1


def test_plan_cpu():
    assert model_catalog.plan(_hw(ram=8.0, cores=4)).spec.size_gb <= 2.5
    assert model_catalog.plan(_hw(ram=32.0, cores=16)).spec.key == "llama3.1-8b"
    assert model_catalog.plan(_hw(ram=32.0, cores=4)).spec.size_gb <= 4  # big models are slow on few cores
    assert model_catalog.plan(_hw(ram=2.0, cores=2)).spec.key in ("qwen2.5-0.5b", "qwen2.5-1.5b")
    assert model_catalog.plan(_hw(ram=16.0)).n_gpu_layers == 0


def test_plan_without_gpu_build_uses_cpu():
    assert model_catalog.plan(_hw("cuda", vram=8.0), gpu_offload_supported=False).n_gpu_layers == 0


def test_plan_override(monkeypatch):
    monkeypatch.setattr(config, "LLM_MODEL", "qwen2.5-0.5b")
    monkeypatch.setattr(config, "LLM_GPU_LAYERS", "0")
    p = model_catalog.plan(_hw("cuda", vram=8.0))
    assert p.spec.key == "qwen2.5-0.5b" and p.n_gpu_layers == 0
