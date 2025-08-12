import os, sys, shutil, tempfile, subprocess
from pathlib import Path

from PySide6 import QtCore, QtWidgets
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import QLabel
from PySide6.QtCore import QSettings

# -------------------- Worker da transcrição (roda em QThread) --------------------
class TranscriberWorker(QtCore.QObject):
    log_sig = QtCore.Signal(str)
    done_sig = QtCore.Signal(bool, str)  # ok, caminho_saida_ou_msg

    def __init__(self, audio_path: Path, modo: str, parent=None):
        super().__init__(parent)
        self.audio_path = audio_path
        self.modo = modo

    def _emit(self, msg: str):
        self.log_sig.emit(msg)

    def _settings(self) -> QSettings:
        # guarda preferências no Registro (Windows)
        return QSettings("HNL", "TranscreverQt")

    def _save_ffmpeg_path(self, path: str):
        s = self._settings()
        s.setValue("ffmpeg_path", path)

    def _load_ffmpeg_path(self) -> str | None:
        s = self._settings()
        v = s.value("ffmpeg_path", type=str)
        return v if v else None

    def _ask_ffmpeg_path(self) -> str | None:
        QtWidgets.QMessageBox.information(self, "FFmpeg",
            "FFmpeg não encontrado.\nSelecione o arquivo ffmpeg.exe (uma única vez).")
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Localizar ffmpeg.exe", "", "Executável (ffmpeg.exe)"
        )
        if path and Path(path).name.lower() == "ffmpeg.exe":
            self._save_ffmpeg_path(path)
            return path
        return None

    def _find_ffmpeg(self) -> str | None:
        # 0) já salvo nas preferências
        saved = self._load_ffmpeg_path()
        if saved and Path(saved).exists():
            return saved

        # 1) pasta local ao exe: dist\TranscreverQt\ffmpeg\ffmpeg.exe
        ffmpeg_rel = Path(__file__).parent / "ffmpeg" / "ffmpeg.exe"
        if ffmpeg_rel.exists():
            self._save_ffmpeg_path(str(ffmpeg_rel))
            return str(ffmpeg_rel)

        # 2) PATH
        import shutil, os
        cmd = shutil.which("ffmpeg")
        if cmd:
            self._save_ffmpeg_path(cmd)
            return cmd

        # 3) locais comuns (winget / Program Files)
        candidatos = [
            r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-7.1.1-full_build\bin\ffmpeg.exe",
            r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
            r"C:\Program Files (x86)\ffmpeg\bin\ffmpeg.exe",
        ]
        for c in candidatos:
            p = Path(os.path.expandvars(c))
            if p.exists():
                self._save_ffmpeg_path(str(p))
                return str(p)

        # 4) última chance: pedir ao usuário
        return self._ask_ffmpeg_path()


    def _to_wav16k(self, ffmpeg_cmd: str, in_path: Path) -> Path:
        self._emit("Convertendo com FFmpeg...")
        self._tmpdir = tempfile.TemporaryDirectory()
        out_wav = Path(self._tmpdir.name) / (in_path.stem + "_16k.wav")
        cmd = [ffmpeg_cmd, "-y", "-i", str(in_path), "-ar", "16000", "-ac", "1", "-f", "wav", str(out_wav)]
        proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if proc.returncode != 0 or not out_wav.exists():
            tail = "\n".join(proc.stderr.splitlines()[-10:])
            raise RuntimeError(f"Falha ao converter áudio.\n--- stderr ---\n{tail}")
        return out_wav

    @QtCore.Slot()
    def run(self):
        try:
            try:
                from faster_whisper import WhisperModel
            except Exception as e:
                self.done_sig.emit(False, f"faster-whisper não instalado: {e}")
                return

            ffmpeg_cmd = self._find_ffmpeg()
            if not ffmpeg_cmd:
                self.done_sig.emit(False, "FFmpeg não encontrado. Instale com: winget install --silent Gyan.FFmpeg")
                return

            if self.modo == "preciso":
                modelo, beam, best, temp, chunk = "small", 5, 5, 0.2, 30
            else:
                modelo, beam, best, temp, chunk = "base", 3, 3, 0.0, 20

            cpu_threads = max(1, os.cpu_count() or 1)

            try:
                wav = self._to_wav16k(ffmpeg_cmd, self.audio_path)
            except Exception as e:
                self.done_sig.emit(False, str(e)); return

            self._emit(f"Carregando modelo: {modelo} (threads: {cpu_threads})...")
            try:
                model = WhisperModel(
                    modelo,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=cpu_threads,
                    num_workers=1
                )
            except Exception as e:
                self.done_sig.emit(False, f"Falha ao carregar modelo: {e}"); return

            has_vad = False
            try:
                import onnxruntime  # noqa
                has_vad = True
            except Exception:
                self._emit("Aviso: onnxruntime indisponível; VAD será desativado.")

            kwargs = dict(
                language="pt",
                beam_size=beam,
                best_of=best,
                temperature=temp,
                condition_on_previous_text=True,
                chunk_length=chunk,
                no_speech_threshold=0.3,
                compression_ratio_threshold=2.4,
                log_prob_threshold=-1.0,
            )
            if has_vad:
                kwargs.update(vad_filter=True, vad_parameters={"min_silence_duration_ms": 500})

            out_txt = self.audio_path.with_suffix(".txt")
            self._emit("Transcrevendo... (pode levar alguns minutos)")

            def exec_transcribe(_kwargs):
                segments, info = model.transcribe(str(wav), **_kwargs)
                with open(out_txt, "w", encoding="utf-8") as f:
                    for seg in segments:
                        t = (seg.text or "").strip()
                        if t:
                            f.write(t + "\n")
                            f.flush()
                            self._emit(t)

            try:
                exec_transcribe(kwargs)
            except Exception as e:
                if "VAD filter requires the onnxruntime" in str(e):
                    self._emit("VAD falhou; transcrevendo sem VAD...")
                    kwargs.pop("vad_filter", None)
                    kwargs.pop("vad_parameters", None)
                    exec_transcribe(kwargs)
                else:
                    raise

            self.done_sig.emit(True, str(out_txt))
        except Exception as e:
            self.done_sig.emit(False, f"Erro inesperado: {e}")

# -------------------- Janela principal --------------------
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Sistema de Transcrição - HNL TI")
        self.resize(820, 600)

        # Widgets
        self.le_arquivo = QtWidgets.QLineEdit()
        self.btn_browse = QtWidgets.QPushButton("Selecionar...")
        self.btn_browse.clicked.connect(self._browse)

        self.cmb_modo = QtWidgets.QComboBox()
        self.cmb_modo.addItems(["preciso", "rapido"])
        self.cmb_modo.setCurrentText("preciso")

        self.btn_transcrever = QtWidgets.QPushButton("Transcrever")
        self.btn_transcrever.clicked.connect(self._start)

        self.btn_sair = QtWidgets.QPushButton("Sair")
        self.btn_sair.clicked.connect(self.close)

        self.txt_log = QtWidgets.QPlainTextEdit()
        self.txt_log.setReadOnly(True)

        # Layout
        top = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(top)
        grid.addWidget(QtWidgets.QLabel("Arquivo de áudio:"), 0, 0)
        grid.addWidget(self.le_arquivo, 0, 1)
        grid.addWidget(self.btn_browse, 0, 2)
        grid.addWidget(QtWidgets.QLabel("Modo:"), 1, 0)
        grid.addWidget(self.cmb_modo, 1, 1)
        grid.addWidget(self.btn_transcrever, 1, 2)
        grid.addWidget(self.txt_log, 2, 0, 1, 3)
        grid.addWidget(self.btn_sair, 3, 2)
        self.setCentralWidget(top)

        self.thread = None
        self.worker = None

    def _browse(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Selecionar áudio",
            "", "Áudio (*.m4a *.mp3 *.wav *.aac *.flac *.ogg);;Todos (*.*)"
        )
        if path:
            self.le_arquivo.setText(path)

    def _append(self, msg: str):
        self.txt_log.appendPlainText(msg)

    def _start(self):
        audio = self.le_arquivo.text().strip()
        if not audio:
            QtWidgets.QMessageBox.warning(self, "Aviso", "Selecione um arquivo de áudio.")
            return
        p = Path(audio)
        if not p.exists():
            QtWidgets.QMessageBox.warning(self, "Aviso", "Arquivo não encontrado.")
            return

        # A lógica de checagem do ffmpeg foi movida para o worker
        # para evitar o erro de atributo. A thread do worker
        # já faz essa verificação no método run().

        self.txt_log.clear()
        self.btn_transcrever.setEnabled(False)

        self.thread = QtCore.QThread(self)
        self.worker = TranscriberWorker(p, self.cmb_modo.currentText())
        self.worker.moveToThread(self.thread)
        self.worker.log_sig.connect(self._append)
        self.worker.done_sig.connect(self._done)
        self.thread.started.connect(self.worker.run)
        self.thread.start()

    @QtCore.Slot(bool, str)
    def _done(self, ok: bool, msg: str):
        if ok:
            self._append(f"\nOK! Transcrição salva em:\n{msg}")
        else:
            self._append(f"\nERRO: {msg}")
        self.btn_transcrever.setEnabled(True)
        # encerrar thread
        self.thread.quit()
        self.thread.wait()
        self.worker = None
        self.thread = None

# -------------------- main --------------------
def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setWindowIcon(QIcon("icone.png"))
    w = MainWindow()
    w.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
