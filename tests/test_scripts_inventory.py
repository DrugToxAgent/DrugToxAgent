from pathlib import Path
import subprocess


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT_ROOT / "scripts"


def test_obsolete_script_inventory_is_absent():
    retired = [
        "evaluate_consensus.py",
        "evaluate_mechanisms.py",
        "evaluate_rescue.py",
        "evaluate_toxicity.py",
        "demo_langgraph.py",
        "demo_langgraph_loop.py",
        "demo_literature_agent.py",
        "e2e_bioisostere.py",
        "e2e_literature.py",
        "test_bioisostere_e2e.py",
        "test_literature_e2e.py",
        "test_openrouter.py",
        "run_matrine_rescue_case.py",
        # Retired paper/report generators (see .gitignore)
        "generate_detox_summary_figure.py",
        "generate_matrine_docx.py",
        "make_fostamatinib_deep_case_figure.py",
        "make_fostamatinib_sketch_variants.py",
        "normalize_tool_survey_metrics.py",
    ]
    assert all(not (SCRIPTS / path).exists() for path in retired)


def test_current_report_and_operation_scripts_remain():
    retained = [
        "bake_cases.py",
        "calibration_eval.py",
        "check_simg_worker.ps1",
        "install_simg_worker_task.ps1",
        "setup_simg_worker.sh",
        "setup_simg_wsl.ps1",
        "smoke_simg_worker.ps1",
        "start_simg_worker.ps1",
        "start_simg_worker.sh",
    ]
    assert all((SCRIPTS / path).is_file() for path in retained)


def test_generated_report_locations_are_ignored():
    ignored = [
        "artifacts/example.pdf",
        "outputs/example.pptx",
        "qa_render/example.pdf",
        "_docx_audit_render/page-1.png",
        ".codex_tmp/run.log",
        "data/admetopt_cache/example.json",
    ]
    for relative in ignored:
        assert _is_ignored(relative)


def _is_ignored(relative: str) -> bool:
    import subprocess

    result = subprocess.run(
        ["git", "check-ignore", "-q", "--", relative],
        cwd=PROJECT_ROOT,
        check=False,
    )
    return result.returncode == 0
