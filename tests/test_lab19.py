"""Тесты ЛР 19. Запуск: ``python -m unittest discover -s tests -v`` из корня проекта."""
from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import metrics  # noqa: E402
import processing as P  # noqa: E402
import synth  # noqa: E402
from audioio import collect_inputs, read_wav, write_wav  # noqa: E402
from cli import main  # noqa: E402
from errors import AudioIOError, ParameterError  # noqa: E402

FS = 16000


class IRTest(unittest.TestCase):
    def test_length_and_direct(self) -> None:
        h = P.synth_ir(FS, 1.0, seed=1, direct=4.0, length_factor=1.5)
        self.assertEqual(h.size, 24000)
        self.assertEqual(h[0], 4.0)

    def test_reproducible(self) -> None:
        self.assertTrue(np.array_equal(P.synth_ir(FS, 0.5, 3), P.synth_ir(FS, 0.5, 3)))
        self.assertFalse(np.array_equal(P.synth_ir(FS, 0.5, 3), P.synth_ir(FS, 0.5, 4)))

    def test_invalid_parameters(self) -> None:
        for bad in ({"rt60": 0.0}, {"rt60": -1.0}, {"rt60": 50.0}, {"rt60": 1.0, "direct": -1.0},
                    {"rt60": 1.0, "length_factor": 0.5}):
            with self.assertRaises(ParameterError, msg=str(bad)):
                P.synth_ir(FS, **bad)

    def test_octave_above_nyquist(self) -> None:
        with self.assertRaises(ParameterError):
            P.octave_sos(8000, 4000)  # верхняя граница 5657 Гц > Найквиста 4000 Гц


class RT60Test(unittest.TestCase):
    def test_edc_starts_at_zero_and_decreases(self) -> None:
        t, edc, _ = P.schroeder_edc(P.synth_ir(FS, 0.8, 2), FS, noise_comp=False)
        self.assertAlmostEqual(float(edc[0]), 0.0, places=6)
        self.assertTrue(np.all(np.diff(edc) <= 1e-9))

    def test_estimates_match_set_value(self) -> None:
        for rt in (0.3, 1.2, 2.5):
            est = P.estimate_rt60(P.synth_ir(FS, rt, seed=5), FS)
            for name in ("t20", "t30", "edt"):
                self.assertAlmostEqual(est[name], rt, delta=0.05 * rt, msg=f"{name} при RT60={rt}")

    def test_noise_compensation_helps(self) -> None:
        h = P.synth_ir(FS, 1.2, seed=1)
        hn = h + np.random.default_rng(5).normal(0, 10 ** (-40 / 20), h.size)
        plain = P.estimate_rt60(hn, FS, noise_comp=False)["t20"]
        comp = P.estimate_rt60(hn, FS, noise_comp=True)["t20"]
        self.assertLess(abs(comp - 1.2), abs(plain - 1.2))
        self.assertAlmostEqual(comp, 1.2, delta=0.1)

    def test_undefined_when_range_not_reachable(self) -> None:
        h = P.synth_ir(FS, 1.2, seed=1)
        hn = h + np.random.default_rng(5).normal(0, 10 ** (-20 / 20), h.size)
        self.assertTrue(math.isnan(P.estimate_rt60(hn, FS)["t30"]))

    def test_deconvolution_recovers_ir(self) -> None:
        x = synth.noise_burst(FS)
        h = P.synth_ir(FS, 0.9, seed=19)
        wet = P.reverberate(x, h, match_peak=False)
        h_est = P.estimate_ir_deconv(wet, x, FS, eps_rel=1e-3)
        self.assertAlmostEqual(P.estimate_rt60(h_est, FS)["t20"], 0.9, delta=0.1)

    def test_banded_ir(self) -> None:
        h = P.synth_ir_banded(FS, (1.6, 1.5, 1.3, 1.1, 0.8, 0.5), seed=2)
        res = P.octave_band_rt60(h, FS)
        self.assertGreater(res[0]["t20"], res[-1]["t20"])  # низкие частоты звучат дольше
        with self.assertRaises(ParameterError):
            P.synth_ir_banded(FS, (1.0, 1.0), seed=1)


class ReverbTest(unittest.TestCase):
    def test_length(self) -> None:
        x, h = np.random.default_rng(0).standard_normal(1000), P.synth_ir(FS, 0.3, 1)
        self.assertEqual(P.reverberate(x, h).size, x.size + h.size - 1)

    def test_peak_matched_and_mix_validation(self) -> None:
        x = 0.5 * np.sin(2 * np.pi * 440 * np.arange(4000) / FS)
        y = P.reverberate(x, P.synth_ir(FS, 0.3, 1))
        self.assertAlmostEqual(float(np.max(np.abs(y))), 0.5, places=6)
        with self.assertRaises(ParameterError):
            P.reverberate(x, P.synth_ir(FS, 0.3, 1), mix=1.5)

    def test_noise_snr(self) -> None:
        x = np.sin(2 * np.pi * 100 * np.arange(FS) / FS)
        y = P.add_noise_snr(x, 20.0, seed=1)
        self.assertAlmostEqual(metrics.snr_db(x, y), 20.0, delta=0.5)


class AudioIOTest(unittest.TestCase):
    def test_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            x = 0.5 * np.sin(2 * np.pi * 300 * np.arange(FS) / FS)
            p = write_wav(Path(d) / "папка" / "тон.wav", FS, x)
            fs, y, info = read_wav(p)
            self.assertEqual((fs, info.bits, info.channels), (FS, 16, 1))
            self.assertLess(float(np.max(np.abs(x - y))), 1e-4)

    def test_overload_is_normalized_with_warning(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = write_wav(Path(d) / "loud.wav", FS, np.array([0.0, 1.5, -1.5, 0.2]))
            self.assertLessEqual(float(np.max(np.abs(read_wav(p)[1]))), 0.99 + 1e-4)

    def test_errors(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(AudioIOError):
                read_wav(Path(d) / "нет.wav")
            txt = Path(d) / "a.txt"
            txt.write_text("x")
            with self.assertRaises(AudioIOError):
                read_wav(txt)
            fake = Path(d) / "fake.wav"
            fake.write_bytes(b"not a wav file at all")
            with self.assertRaises(AudioIOError):
                read_wav(fake)
            empty = Path(d) / "empty"
            empty.mkdir()
            with self.assertRaises(AudioIOError):
                collect_inputs(empty)  # нет WAV


class CliTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.wav = write_wav(self.dir / "in" / "dry.wav", FS, synth.noise_burst(FS))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_reverb_outputs(self) -> None:
        out = self.dir / "out"
        code = main(["--method", "reverb", "--input", str(self.wav), "--output", str(out), "--rt60", "0.8", "--quiet"])
        self.assertEqual(code, 0)
        for name in ("dry_reverb.wav", "dry_ir.wav", "dry_info.txt", "dry_reverb_compare.png", "results_reverb.csv"):
            self.assertTrue((out / name).is_file(), name)

    def test_measure_with_dry(self) -> None:
        out = self.dir / "out"
        main(["--method", "reverb", "--input", str(self.wav), "--output", str(out), "--rt60", "0.8", "--quiet"])
        code = main(["--method", "measure", "--input", str(out / "dry_ir.wav"), "--is-ir", "--rt60", "0.8",
                     "--output", str(out / "m"), "--quiet"])
        self.assertEqual(code, 0)

    def test_errors_give_nonzero_code(self) -> None:
        out = str(self.dir / "out")
        empty = self.dir / "empty"
        empty.mkdir()
        self.assertEqual(main(["--method", "reverb", "--input", str(self.dir / "нет.wav"), "--output", out, "--quiet"]), 1)
        self.assertEqual(main(["--method", "reverb", "--input", str(empty), "--output", out, "--quiet"]), 1)
        self.assertEqual(main(["--method", "reverb", "--input", str(self.wav), "--output", out, "--rt60", "-1", "--quiet"]), 1)
        self.assertEqual(main(["--method", "reverb", "--input", str(self.wav), "--output", out, "--mix", "2", "--quiet"]), 1)
        self.assertEqual(main(["--method", "reverb", "--input", str(self.wav), "--output", out, "--ir-model", "banded",
                               "--band-rt60", "1,2", "--quiet"]), 1)


if __name__ == "__main__":
    unittest.main()
