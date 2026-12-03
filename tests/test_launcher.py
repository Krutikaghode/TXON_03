import sys

from image_reader import launcher


def test_launcher_runs_streamlit_with_app(monkeypatch):
    seen = {}

    def fake_main():
        seen["argv"] = list(sys.argv)
        return 0

    monkeypatch.setattr("streamlit.web.cli.main", fake_main)
    monkeypatch.setattr(sys, "argv", ["imgread-app", "--server.port", "8502"])
    assert launcher.main() == 0
    argv = seen["argv"]
    assert argv[:3] == ["streamlit", "run", str(launcher.APP_PATH)]
    assert launcher.APP_PATH.is_file()
    assert argv[-2:] == ["--server.port", "8502"]
    assert "--browser.gatherUsageStats" in argv
