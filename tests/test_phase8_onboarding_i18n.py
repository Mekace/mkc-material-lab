"""Tests for English-First Startup, Live EN/TR Switching & Driver.js-Style Spotlight Onboarding Tour.

Note: PySide6 and ui.* imports remain deferred inside test functions to preserve
Phase 1's strict core/ independence check.
"""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "tests" / "output"


def test_always_starts_in_english_and_switches_tr_en_live(tmp_path: Path) -> None:
    """Application always launches in English ('en') and switches cleanly between EN and TR live."""
    from PySide6.QtWidgets import QApplication

    from ui.i18n import get_language
    from ui.main_window import MainWindow
    from ui.theme import apply_blueprint_theme

    app = QApplication.instance() or QApplication([])
    apply_blueprint_theme(app)

    state_file = tmp_path / "ui_state.json"
    window = MainWindow(auto_tour=False, ui_state_path=state_file)
    window._skip_close_prompt = True
    try:
        window.resize(1460, 880)
        window.show()
        app.processEvents()

        # 1) Default launch language MUST always be English
        assert get_language() == "en"
        assert window.lang_en_btn.isChecked() is True
        assert window.lang_tr_btn.isChecked() is False
        assert window.file_menu.title() == "File"
        assert window.edit_menu.title() == "Edit"
        assert window.help_menu.title() == "Help"
        assert window.layer_panel.panel_title_lbl.text() == "LAYER STACK"
        assert window.layer_panel.add_btn.text() == "+ Add"
        assert window.viewport.single_btn.text() == "2D Single"
        assert window.inspector_panel.panel_title_lbl.text() == "INSPECTOR"
        assert window.btn_guide.text() == "? Guide"

        # 2) Live switch to Turkish (zero restart)
        window.set_ui_language("tr")
        app.processEvents()
        assert get_language() == "tr"
        assert window.lang_tr_btn.isChecked() is True
        assert window.file_menu.title() == "Dosya"
        assert window.edit_menu.title() == "Düzenle"
        assert window.help_menu.title() == "Yardım"
        assert window.layer_panel.panel_title_lbl.text() == "KATMAN YIĞINI"
        assert window.layer_panel.add_btn.text() == "+ Ekle"
        assert window.viewport.single_btn.text() == "2D Tekli"
        assert window.inspector_panel.panel_title_lbl.text() == "ÖZELLİK DENETÇİSİ"
        assert window.btn_guide.text() == "? Rehber"

        # 3) Live switch back to English
        window.set_ui_language("en")
        app.processEvents()
        assert get_language() == "en"
        assert window.file_menu.title() == "File"
        assert window.layer_panel.panel_title_lbl.text() == "LAYER STACK"

        # Switch back to TR right before closing to verify next launch still starts in EN!
        window.set_ui_language("tr")
    finally:
        window.close()
        app.processEvents()

    # 4) Fresh MainWindow MUST always start in English again
    window2 = MainWindow(auto_tour=False, ui_state_path=state_file)
    window2._skip_close_prompt = True
    try:
        assert get_language() == "en"
        assert window2.file_menu.title() == "File"
        assert window2.lang_en_btn.isChecked() is True
    finally:
        window2.close()
        app.processEvents()


def test_spotlight_onboarding_tour_first_run_navigation_replay_and_screenshots(
    tmp_path: Path,
) -> None:
    """Driver.js-style spotlight tour auto-opens on first run, avoids overlapping target, translates live, and replays anytime."""
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication

    from ui.i18n import load_ui_state
    from ui.main_window import MainWindow
    from ui.theme import apply_blueprint_theme

    app = QApplication.instance() or QApplication([])
    apply_blueprint_theme(app)

    state_file = tmp_path / "ui_state.json"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    window = MainWindow(auto_tour=True, ui_state_path=state_file)
    window._skip_close_prompt = True
    try:
        window.resize(1460, 880)
        window.show()

        # Pump Qt event loop briefly for the 220ms first-run auto-tour timer
        loop = QEventLoop()
        QTimer.singleShot(320, loop.quit)
        loop.exec()
        app.processEvents()

        # 1) Tour auto-opened on first run in English
        tour = window.tour_overlay
        assert tour.is_active is True
        assert tour.current_index == 0
        assert tour.step_count == 8
        assert "Welcome" in tour.title_lbl.text()
        window.grab().save(str(OUTPUT_DIR / "tour_step1_welcome_en.png"))

        # 2) Step 2: Spotlight cutout around Layer Stack (verify non-overlapping popover!)
        tour.next_step()
        app.processEvents()
        assert tour.current_index == 1
        assert tour._spotlight_rect is not None
        assert not tour.card.geometry().intersects(tour._spotlight_rect)
        window.grab().save(str(OUTPUT_DIR / "tour_step2_spotlight_en.png"))

        # 3) Live EN -> TR switch directly via the inline TR button inside the tour card!
        tour.lang_tr_btn.click()
        app.processEvents()
        assert tour.lang_tr_btn.isChecked() is True
        assert window.lang_tr_btn.isChecked() is True
        assert "ADIM 2 / 8" == tour.step_badge.text()
        assert "Sıfırdan Materyal" in tour.title_lbl.text()
        window.grab().save(str(OUTPUT_DIR / "tour_step2_spotlight_tr.png"))

        # Switch back to EN via inline EN button
        tour.lang_en_btn.click()
        tour.prev_step()
        assert tour.current_index == 0

        for expected_idx in range(1, tour.step_count):
            tour.next_step()
            app.processEvents()
            assert tour.current_index == expected_idx

        # Step 6 activated PBR tab and Step 7 activated Presets tab; Finish closes & restores tabs
        tour.next_step()  # Finish on last step
        app.processEvents()
        assert tour.is_active is False
        assert load_ui_state(state_file).get("tour_completed") is True
        assert window.layer_panel.left_stack.currentIndex() == 0
        assert window.inspector_panel.tab_stack.currentIndex() == 0

        # 4) Replay anytime via top header '? Guide' button
        window.btn_guide.click()
        app.processEvents()
        assert tour.is_active is True
        assert tour.current_index == 0
        tour.finish(completed=False)
        assert tour.is_active is False
    finally:
        window.close()
        app.processEvents()

    # 5) Second launch with completed state file must NOT auto-open the tour
    window2 = MainWindow(auto_tour=True, ui_state_path=state_file)
    window2._skip_close_prompt = True
    try:
        window2.show()
        loop2 = QEventLoop()
        QTimer.singleShot(300, loop2.quit)
        loop2.exec()
        assert window2.tour_overlay.is_active is False
    finally:
        window2.close()
        app.processEvents()
