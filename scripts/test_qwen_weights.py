"""Tests of qwen_weights.py: the f8e4m3 and Q4_0 codes, their scales, and the quantized weight files.

    python3 -m unittest discover -s scripts -p 'test_*.py'

The test that compares the codes with the ml_dtypes package runs only when that package is
installed.

Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
See LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""

import json
import os
import struct
import tempfile
import unittest

import numpy as np

import convert
import make_tiny_model
import qwen_weights as q

try:
    import ml_dtypes
except ImportError:
    ml_dtypes = None


class Codes(unittest.TestCase):
    @unittest.skipIf(ml_dtypes is None, "needs the ml_dtypes package")
    def test_codes_equal_those_of_ml_dtypes(self):
        rng = np.random.default_rng(1)
        values = rng.standard_normal(200_000) * np.exp(rng.uniform(-14, 6, 200_000))
        values = np.clip(values, -448, 448).astype(np.float32)
        # The values halfway between two codes, where ties to even decide.
        positive = q.E4M3[:0x7F].astype(np.float64)
        halfway = ((positive[:-1] + positive[1:]) / 2).astype(np.float32)
        for x in (values, halfway, -halfway):
            expected = x.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
            np.testing.assert_array_equal(q.f32_to_e4m3(x), expected)

    def test_values_of_some_codes(self):
        self.assertEqual(q.E4M3[0x38], 1.0)
        self.assertEqual(q.E4M3[0x7E], 448.0)
        self.assertEqual(q.E4M3[0xFE], -448.0)
        self.assertEqual(q.E4M3[0x08], 2.0**-6)
        self.assertEqual(q.E4M3[0x01], 2.0**-9)
        self.assertTrue(np.isnan(q.E4M3[0x7F]) and np.isnan(q.E4M3[0xFF]))

    def test_values_above_448_become_448(self):
        codes = q.f32_to_e4m3(np.float32([449.0, 1000.0, -500.0]))
        self.assertEqual(codes.tolist(), [0x7E, 0x7E, 0xFE])


class BlockScales(unittest.TestCase):
    def setUp(self):
        # 300 x 260 has blocks that the edges of the matrix cut short.
        rng = np.random.default_rng(2)
        self.matrix = (rng.standard_normal((300, 260)) * rng.uniform(0.01, 2.0, (300, 1))).astype(np.float32)
        self.codes, self.scales = q.quantize_fp8(self.matrix)

    def test_the_largest_weight_of_each_block_gets_code_448(self):
        self.assertEqual(self.scales.shape, (3, 3))
        for i in range(3):
            for j in range(3):
                block = self.codes[i * 128 : (i + 1) * 128, j * 128 : (j + 1) * 128]
                self.assertEqual(int((block & 0x7F).max()), 0x7E)
                # The agreed scale: the largest size in the block divided by 448.
                largest = np.float32(np.abs(self.matrix[i * 128 : (i + 1) * 128, j * 128 : (j + 1) * 128]).max())
                self.assertEqual(self.scales[i, j], largest / np.float32(448.0))

    def test_each_weight_is_within_half_a_step(self):
        tensors = {"m": ("f8e4m3", self.codes), "m.scale": ("f32", self.scales)}
        widened = q.widen(tensors, "m")
        scale = np.repeat(np.repeat(self.scales, 128, axis=0), 128, axis=1)[:300, :260]
        # A step is 1/8 of the power of two below a value, and 2^-9 below 2^-6, times the scale.
        size = np.abs(self.matrix) / scale
        step = np.where(size < 2.0**-6, 2.0**-9, 2.0 ** (np.floor(np.log2(np.maximum(size, 2.0**-6))) - 3))
        self.assertTrue(np.all(np.abs(widened - self.matrix) <= step / 2 * scale * (1 + 1e-6)))

    def test_a_block_of_zeros_has_scale_one(self):
        codes, scales = q.quantize_fp8(np.zeros((128, 128), dtype=np.float32))
        self.assertEqual(scales.tolist(), [[1.0]])
        self.assertEqual(int(codes.max()), 0)


def q4_0_one_row(row):
    """The Q4_0 codes and scales of one row, with the loop of quantize_row_q4_0_ref of llama.cpp,
    in float32 scalars."""
    codes, scales = [], []
    for start in range(0, len(row), 32):
        block = row[start : start + 32]
        largest, extreme = np.float32(0), np.float32(0)
        for v in block:
            if largest < abs(v):
                largest, extreme = abs(v), v
        d = np.float32(extreme / np.float32(-8))
        inverse = np.float32(1) / d if d else np.float32(0)
        codes += [min(15, int(np.float32(v * inverse) + np.float32(8.5))) for v in block]
        scales.append(np.float16(d))
    return codes, scales


def q4_0_one_row_with_importance(row, importance):
    """The Q4_0 codes and scales of one row, with the loops of quantize_row_q4_0_impl and
    make_qx_quants of llama.cpp, in float32 scalars. A group of zeros gets code 8, as above."""
    f = np.float32
    sum_x2 = f(0)
    for v in row:
        sum_x2 = f(sum_x2 + f(v * v))
    sigma2 = f(sum_x2 / f(len(row)))
    codes, scales = [], []
    for start in range(0, len(row), 32):
        x = row[start : start + 32]
        w = [f(importance[start + j] * np.sqrt(f(sigma2 + f(x[j] * x[j])))) for j in range(32)]
        largest, extreme = f(0), f(0)
        for v in x:
            if largest < abs(v):
                largest, extreme = abs(v), v
        if largest == 0:
            codes += [8] * 32
            scales.append(np.float16(0))
            continue

        def round_all(iscale):
            sumlx, suml2, levels = f(0), f(0), []
            for j in range(32):
                # nearest_int of llama.cpp rounds a value halfway between two integers to the even one.
                level = max(-8, min(7, int(np.rint(f(iscale * x[j])))))
                levels.append(level + 8)
                sumlx = f(sumlx + f(f(w[j] * x[j]) * f(level)))
                suml2 = f(suml2 + f(f(w[j] * f(level)) * f(level)))
            return sumlx, suml2, levels

        sumlx, suml2, chosen = round_all(f(f(-8) / extreme))
        scale = f(sumlx / suml2) if suml2 else f(0)
        best = f(scale * sumlx)
        for i in [i for i in range(-9, 10) if i != 0]:
            sumlx, suml2, levels = round_all(f(-f(f(8) + f(f(0.1) * f(i))) / extreme))
            if suml2 > 0 and f(sumlx * sumlx) > f(best * suml2):
                chosen, scale = levels, f(sumlx / suml2)
                best = f(scale * sumlx)
        codes += chosen
        scales.append(np.float16(scale))
    return codes, scales


class Q4_0(unittest.TestCase):
    def test_codes_and_scales_equal_those_of_the_llama_cpp_loop(self):
        rng = np.random.default_rng(3)
        matrix = (rng.standard_normal((6, 256)) * rng.uniform(0.001, 3, (6, 1))).astype(np.float32)
        matrix[1, :32] = 0  # a group of zeros gets scale 0 and code 8
        matrix[2, 32:64] = 0.25  # a group of one value
        # Scale 1, and weights halfway between two codes: llama.cpp rounds them up, not to even.
        matrix[3, :32] = np.float32([-8] + [k + 0.5 for k in range(-8, 7)] * 2 + [7.5])
        # Two weights of the largest size: the first one sets the sign of the scale.
        matrix[4, 64:96] = np.float32([-4, 4] + [1] * 30)
        # A group of -0.0 gets the scale -0.0, as one of +0.0 does.
        matrix[5, :32] = np.float32(-0.0)
        packed, scales = q.quantize_q4_0(matrix)
        codes = q.unpack_u4(packed)
        for r in range(len(matrix)):
            expected_codes, expected_scales = q4_0_one_row(matrix[r])
            self.assertEqual(codes[r].tolist(), expected_codes)
            # The bits, so that -0.0 and +0.0 differ.
            self.assertEqual(scales[r].view(np.uint16).tolist(), [int(s.view(np.uint16)) for s in expected_scales])
        self.assertEqual(codes[1, :32].tolist(), [8] * 32)

    def test_codes_fill_each_word_from_its_low_bits(self):
        # The weight of largest size is -8, so the scale is 1 and weight x gets code x + 8.
        row = np.tile(np.arange(-8, 8, dtype=np.float32), 2)
        packed, scales = q.quantize_q4_0(row[None, :])
        self.assertEqual(scales.tolist(), [[1.0]])
        words = packed.view("<u4")
        self.assertEqual([hex(w) for w in words[0]], ["0x76543210", "0xfedcba98"] * 2)

    def test_each_weight_is_within_half_a_step(self):
        rng = np.random.default_rng(4)
        matrix = (rng.standard_normal((300, 256)) * rng.uniform(0.01, 2.0, (300, 1))).astype(np.float32)
        packed, scales = q.quantize_q4_0(matrix)
        widened = q.widen({"m": ("u4", packed), "m.scale": ("f16", scales)}, "m")
        step = np.repeat(np.abs(scales.astype(np.float32)), 32, axis=1)
        error = np.abs(widened - matrix)
        # Code 15 is the top code, so a weight above it in size is up to one step away. The f16
        # copy of the scale adds at most 8 times its rounding.
        top = q.unpack_u4(packed) == 15
        self.assertTrue(np.all(error[~top] <= step[~top] * (0.5 + 8 * 2.0**-11)))
        self.assertTrue(np.all(error <= step * (1 + 8 * 2.0**-11)))
        # The weight of largest size in each group is exact up to the rounding of the scale.
        largest = np.abs(matrix).reshape(300, -1, 32).max(axis=-1)
        widened_largest = np.abs(widened).reshape(300, -1, 32).max(axis=-1)
        np.testing.assert_allclose(widened_largest, largest, rtol=2.0**-11)

    def test_with_importance_codes_and_scales_equal_those_of_the_llama_cpp_loops(self):
        rng = np.random.default_rng(5)
        matrix = (rng.standard_normal((6, 256)) * rng.uniform(0.001, 3, (6, 1))).astype(np.float32)
        matrix[1, :32] = 0  # a group of zeros gets scale 0 and code 8
        # There is no group of one value. All the tries of such a group have the same error, and
        # the order of the float sums, which differs from llama.cpp in NumPy, chooses one.
        # Two rows share each row of importance, as the rows of one expert do.
        importance = rng.uniform(0, 4, (3, 256)).astype(np.float32)
        importance[0, 64:96] = 0  # a group whose errors do not count gets scale 0
        packed, scales = q.quantize_q4_0(matrix, importance)
        codes = q.unpack_u4(packed)
        for r in range(len(matrix)):
            expected_codes, expected_scales = q4_0_one_row_with_importance(matrix[r], importance[r // 2])
            self.assertEqual(codes[r].tolist(), expected_codes, f"row {r}")
            self.assertEqual(scales[r].view(np.uint16).tolist(), [int(s.view(np.uint16)) for s in expected_scales], f"row {r}")
        self.assertEqual(float(scales[0, 2]), 0.0)

    def test_importance_lowers_the_error_that_it_weights(self):
        rng = np.random.default_rng(6)
        matrix = rng.standard_normal((64, 512)).astype(np.float32)
        importance = rng.lognormal(0, 1.5, (1, 512)).astype(np.float32)

        def error(packed, scales):
            widened = q.widen({"m": ("u4", packed), "m.scale": ("f16", scales)}, "m")
            return float((importance * (widened - matrix) ** 2).sum())

        weighted = error(*q.quantize_q4_0(matrix, importance))
        self.assertLess(weighted, 0.9 * error(*q.quantize_q4_0(matrix, np.ones_like(importance))))
        self.assertLess(weighted, 0.9 * error(*q.quantize_q4_0(matrix)))


def q6_0_one_row(row):
    """The 6-bit codes (0 to 63) and scales of one row, with the loop of make_qx_quants(32, 32, x,
    L, 1, NULL) of llama.cpp, in float32 scalars. A group of zeros gets code 32."""
    f = np.float32
    codes, scales = [], []
    for start in range(0, len(row), 32):
        x = row[start : start + 32]
        largest, extreme = f(0), f(0)
        for v in x:
            if largest < abs(v):
                largest, extreme = abs(v), v
        if largest == 0:
            codes += [32] * 32
            scales.append(np.float16(0))
            continue

        def round_all(iscale):
            sumlx, suml2, levels = f(0), f(0), []
            for j in range(32):
                level = max(-32, min(31, int(np.rint(f(iscale * x[j])))))
                levels.append(level + 32)
                w = f(x[j] * x[j])
                sumlx = f(sumlx + f(f(w * x[j]) * f(level)))
                suml2 = f(suml2 + f(f(w * f(level)) * f(level)))
            return sumlx, suml2, levels

        sumlx, suml2, chosen = round_all(f(f(-32) / extreme))
        scale = f(sumlx / suml2) if suml2 else f(0)
        best = f(scale * sumlx)
        for i in [i for i in range(-9, 10) if i != 0]:
            sumlx, suml2, levels = round_all(f(-f(f(32) + f(f(0.1) * f(i))) / extreme))
            if suml2 > 0 and f(sumlx * sumlx) > f(best * suml2):
                chosen, scale = levels, f(sumlx / suml2)
                best = f(scale * sumlx)
        codes += chosen
        scales.append(np.float16(scale))
    return codes, scales


class Q6_0(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.matrix = (rng.standard_normal((48, 96)) * rng.uniform(0.01, 3, (48, 1))).astype(np.float32)
        self.matrix[5, 32:64] = 0
        self.low, self.high, self.scales = q.quantize_q6_0(self.matrix)

    def codes(self):
        return q.unpack_u4(self.low) | (q.unpack_u2(self.high) << 4)

    def test_codes_and_scales_equal_those_of_the_llama_cpp_loop(self):
        # Two tries can have errors that differ only in the order of the float sums, which differs
        # from llama.cpp in NumPy. So a group may keep another try than the loop, but only one whose
        # error is the same up to that rounding, and most groups keep the same one.
        codes, same, groups = self.codes(), 0, 0
        for r in range(len(self.matrix)):
            expected_codes, expected_scales = q6_0_one_row(self.matrix[r])
            for g in range(len(expected_scales)):
                at = slice(32 * g, 32 * g + 32)
                x = self.matrix[r, at]
                ours = (codes[r, at].astype(np.float32) - 32) * np.float32(self.scales[r, g])
                theirs = (np.array(expected_codes[at], dtype=np.float32) - 32) * np.float32(expected_scales[g])
                if codes[r, at].tolist() == expected_codes[at] and self.scales[r, g] == expected_scales[g]:
                    same += 1
                else:
                    self.assertAlmostEqual(float(np.sum(x**2 * (ours - x) ** 2)), float(np.sum(x**2 * (theirs - x) ** 2)), delta=1e-3 * float(np.sum(x**4)) / 32 ** 2, msg=f"row {r} group {g}")
                groups += 1
        self.assertGreater(same, 0.9 * groups)

    def test_codes_fill_each_byte_from_its_low_bits(self):
        codes = self.codes()
        np.testing.assert_array_equal(self.low[:, 0] & 15, codes[:, 0] & 15)
        np.testing.assert_array_equal(self.low[:, 0] >> 4, codes[:, 1] & 15)
        np.testing.assert_array_equal((self.high[:, 0] >> 2) & 3, codes[:, 1] >> 4)
        np.testing.assert_array_equal(self.high[:, 0] >> 6, codes[:, 3] >> 4)

    def test_each_weight_is_within_three_quarters_of_a_step(self):
        tensors = {"m": ("u4", self.low), "m.high": ("u2", self.high), "m.scale": ("f16", self.scales)}
        widened = q.widen(tensors, "m")
        step = np.repeat(np.abs(self.scales.astype(np.float32)), 32, axis=1)
        error = np.abs(widened - self.matrix)
        # The codes round to the step of the best try, and then get the scale of the smallest
        # error for them, which differs from that step by a few percent. So a weight is a little
        # more than half a step away.
        self.assertTrue(np.all(error <= 0.75 * step))
        np.testing.assert_array_equal(widened[5, 32:64], 0)

    def test_the_search_lowers_the_error_of_the_large_weights(self):
        tensors = {"m": ("u4", self.low), "m.high": ("u2", self.high), "m.scale": ("f16", self.scales)}
        searched = np.sum(self.matrix**2 * (q.widen(tensors, "m") - self.matrix) ** 2)
        groups = self.matrix.reshape(48, -1, 32)
        largest = np.take_along_axis(groups, np.abs(groups).argmax(axis=-1)[..., None], axis=-1)
        d = largest / np.float32(-32)
        plain = np.clip(np.rint(groups / np.where(d == 0, 1, d)), -32, 31) * d
        self.assertLess(searched, 0.95 * np.sum(self.matrix**2 * (plain.reshape(48, -1) - self.matrix) ** 2))


class QuantizedFiles(unittest.TestCase):
    def test_the_tiny_model_in_fp8_reads_back(self):
        config, tensors = q.quantize(make_tiny_model.CONFIG, make_tiny_model.tiny_model(), "fp8")
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "tiny-fp8.vxw")
            q.write_weight_file(path, config, tensors)
            read_config, read = q.read_weight_file(path)
            self.assertEqual(read_config["weight_format"], 1)
            self.assertEqual(read_config["tied_embeddings"], 0)
            self.assertEqual(list(read), q.tensor_names(read_config))
            self.assertEqual(read["layers.0.qkv"][0], "f8e4m3")
            self.assertEqual(read["layers.0.qkv.scale"][1].shape, (2, 1))
            np.testing.assert_array_equal(read["layers.0.qkv"][1], q.resolve(tensors["layers.0.qkv"])[1])
            # The embedding table stays bf16, and lm_head is its fp8 copy.
            np.testing.assert_array_equal(read["embed"][1], make_tiny_model.tiny_model()["embed"][1])
            codes, scales = q.quantize_fp8(q.as_f32(read["embed"]))
            np.testing.assert_array_equal(read["lm_head"][1], codes)
            np.testing.assert_array_equal(read["lm_head.scale"][1], scales)

    def test_the_tiny_moe_model_in_q4_0_reads_back(self):
        hf = make_tiny_model.tiny_moe_model()
        config, tensors = convert.convert_tensors(q.config_from_json(make_tiny_model.MOE_CONFIG), hf)
        config, tensors = q.quantize(config, tensors, "q4_0")
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "tiny-moe-q4.vxw")
            q.write_weight_file(path, config, tensors)
            read_config, read = q.read_weight_file(path)
        self.assertEqual(list(read), q.tensor_names(read_config))
        self.assertEqual((read_config["num_experts"], read_config["experts_per_token"]), (8, 2))
        self.assertEqual((read_config["qk_norm"], read_config["qkv_bias"]), (1, 0))
        dtypes = {name.split(".", 2)[-1]: dtype for name, (dtype, _) in read.items()}
        self.assertEqual(dtypes["experts_gate_up"], "u4")
        self.assertEqual(dtypes["experts_gate_up.scale"], "f16")
        self.assertEqual((dtypes["router"], dtypes["q_norm"], dtypes["lm_head"]), ("bf16", "bf16", "f8e4m3"))
        # 8 experts of 2 * 256 rows of 256 weights, two codes in each byte, and a scale for each 32.
        self.assertEqual(read["layers.1.experts_gate_up"][1].shape, (8 * 512, 128))
        self.assertEqual(read["layers.1.experts_gate_up.scale"][1].shape, (8 * 512, 8))
        # Expert 3 of layer 1: its gate rows, then its up rows, each widened from its own codes.
        p = "model.layers.1.mlp.experts.3."
        expected = np.concatenate([q.as_f32(hf[p + "gate_proj.weight"]), q.as_f32(hf[p + "up_proj.weight"])])
        codes, scales = q.quantize_q4_0(expected)
        widened = q.widen(read, "layers.1.experts_gate_up", rows=(3 * 512, 4 * 512))
        np.testing.assert_array_equal(widened, q.widen({"m": ("u4", codes), "m.scale": ("f16", scales)}, "m"))

    def test_the_tiny_moe_model_with_a_6_bit_lm_head_reads_back(self):
        hf = make_tiny_model.tiny_moe_model()
        config, tensors = convert.convert_tensors(q.config_from_json(make_tiny_model.MOE_CONFIG), hf)
        config, tensors = q.quantize(config, tensors, "q4_0_q6")
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "tiny-moe-q4-q6.vxw")
            q.write_weight_file(path, config, tensors)
            read_config, read = q.read_weight_file(path)
        self.assertEqual(read_config["weight_format"], 3)
        self.assertEqual(list(read), q.tensor_names(read_config))
        self.assertEqual(list(read)[-3:], ["lm_head", "lm_head.high", "lm_head.scale"])
        self.assertEqual([read[n][0] for n in list(read)[-3:]], ["u4", "u2", "f16"])
        self.assertEqual(read["layers.1.experts_gate_up"][0], "u4")
        low, high, scales = q.quantize_q6_0(q.as_f32(hf["lm_head.weight"]))
        np.testing.assert_array_equal(read["lm_head"][1], low)
        np.testing.assert_array_equal(read["lm_head.high"][1], high)
        np.testing.assert_array_equal(read["lm_head.scale"][1], scales)

    def test_each_expert_of_the_tiny_moe_model_gets_its_own_importance(self):
        hf = make_tiny_model.tiny_moe_model()
        config, tensors = convert.convert_tensors(q.config_from_json(make_tiny_model.MOE_CONFIG), hf)
        rng = np.random.default_rng(7)
        shapes = q.tensor_shapes(dict(config, weight_format=q.WEIGHT_FORMATS["q4_0"], tied_embeddings=0))
        importance = {}
        for name in [n for n in shapes if q.is_matrix(n) and n != "lm_head"]:
            groups = config["num_experts"] if "experts_" in name else 1
            importance[name] = rng.uniform(0.1, 4, (groups, shapes[name][1])).astype(np.float32)
        config, tensors = q.quantize(config, tensors, "q4_0", importance)
        # Expert 3 of layer 1, with row 3 of the importance of its matrix.
        p = "model.layers.1.mlp.experts.3."
        expected = np.concatenate([q.as_f32(hf[p + "gate_proj.weight"]), q.as_f32(hf[p + "up_proj.weight"])])
        codes, scales = q.quantize_q4_0(expected, importance["layers.1.experts_gate_up"][3:4])
        np.testing.assert_array_equal(q.resolve(tensors["layers.1.experts_gate_up"])[1][3 * 512 : 4 * 512], codes)
        np.testing.assert_array_equal(q.resolve(tensors["layers.1.experts_gate_up.scale"])[1][3 * 512 : 4 * 512], scales)


def header_version(path):
    with open(path, "rb") as f:
        return int.from_bytes(f.read(16)[8:16], "little")


def write_and_read(name, config, tensors):
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, name)
        q.write_weight_file(path, config, tensors)
        read_config, read = q.read_weight_file(path)
        # Copy the arrays out of the memory map before the folder goes away.
        return header_version(path), read_config, {n: (dtype, np.array(a)) for n, (dtype, a) in read.items()}


class Qwen35Files(unittest.TestCase):
    """The weight file of a Qwen3.5 MoE model (arch 1), from the tiny model of make_tiny_model.py."""

    def setUp(self):
        self.hf = make_tiny_model.tiny_qwen35_model()
        self.config, self.tensors = convert.convert_tensors(q.config_from_json(make_tiny_model.QWEN35_CONFIG), self.hf)

    def test_an_old_model_keeps_version_1_and_reads_arch_0(self):
        config, tensors = convert.convert_tensors(q.config_from_json(make_tiny_model.MOE_CONFIG), make_tiny_model.tiny_moe_model())
        version, read_config, _ = write_and_read("tiny-moe.vxw", config, tensors)
        self.assertEqual(version, 1)
        self.assertEqual((read_config["arch"], read_config["full_attention_interval"]), (0, 0))

    def test_the_q4_0_file_has_version_2_and_the_types_of_llama_cpp(self):
        config, tensors = q.quantize(self.config, self.tensors, "q4_0_q6")
        version, c, read = write_and_read("tiny-qwen35-q4.vxw", config, tensors)
        self.assertEqual(version, 2)
        self.assertEqual(list(read), q.tensor_names(c))
        self.assertEqual((c["arch"], c["full_attention_interval"], c["rotary_dim"]), (1, 4, 64))
        self.assertEqual((c["linear_k_heads"], c["linear_v_heads"], c["linear_k_dim"], c["linear_v_dim"]), (2, 4, 128, 128))
        self.assertEqual((c["conv_width"], c["shared_expert_intermediate_size"]), (4, 128))
        dtype = {name: d for name, (d, _) in read.items()}
        # Layers 0 to 2 have a Gated DeltaNet, and layer 3 full attention.
        for name in ("linear_in", "linear_out", "shared_gate_up", "shared_down", "experts_gate_up"):
            self.assertEqual(dtype["layers.0." + name], "u4", name)
        for name in ("attn_norm", "conv", "neg_A", "dt_bias", "linear_norm", "mlp_norm"):
            self.assertEqual(dtype["layers.0." + name], "f32", name)
        self.assertEqual((dtype["layers.3.qkv"], dtype["layers.3.q_norm"], dtype["layers.3.router"]), ("u4", "f32", "bf16"))
        self.assertNotIn("layers.0.qkv", dtype)
        self.assertNotIn("layers.3.linear_in", dtype)
        # q, k, v, z, b and a of 2 key heads and 4 value heads of 128; q, k, v and gate of 4 query
        # heads and 2 key-value heads of 256; the 8 experts and the gate of the shared expert.
        self.assertEqual(read["layers.0.linear_in.scale"][1].shape, (2 * 256 + 2 * 512 + 2 * 4, 256 // 32))
        self.assertEqual(read["layers.3.qkv.scale"][1].shape, (2 * 1024 + 2 * 512, 256 // 32))
        self.assertEqual(read["layers.0.router"][1].shape, (9, 256))

    def test_the_bf16_file_holds_the_hugging_face_tensors_in_its_order(self):
        _, c, read = write_and_read("tiny-qwen35.vxw", self.config, self.tensors)
        hf = {name: q.as_f32(entry) for name, entry in self.hf.items()}
        p = "model.language_model.layers."
        # Each RMSNorm holds 1 + w, except the norm of the DeltaNet output.
        np.testing.assert_array_equal(q.as_f32(read["layers.0.attn_norm"]), hf[p + "0.input_layernorm.weight"] + 1)
        np.testing.assert_array_equal(q.as_f32(read["layers.3.k_norm"]), hf[p + "3.self_attn.k_norm.weight"] + 1)
        np.testing.assert_array_equal(q.as_f32(read["layers.1.linear_norm"]), hf[p + "1.linear_attn.norm.weight"])
        np.testing.assert_array_equal(q.as_f32(read["layers.1.neg_A"]), -np.exp(hf[p + "1.linear_attn.A_log"]))
        np.testing.assert_array_equal(q.as_f32(read["layers.1.conv"]), hf[p + "1.linear_attn.conv1d.weight"][:, 0, :])
        # linear_in: q, k and v, then z, b and a.
        linear_in = q.as_f32(read["layers.2.linear_in"])
        np.testing.assert_array_equal(linear_in[1536:1540], hf[p + "2.linear_attn.in_proj_b.weight"])
        np.testing.assert_array_equal(linear_in[1540:], hf[p + "2.linear_attn.in_proj_a.weight"])
        # qkv: q_proj gives head h 512 rows, its query and then its gate. The file has the query
        # rows of all heads first, and the gate rows of all heads last.
        qkv, q_proj = q.as_f32(read["layers.3.qkv"]), hf[p + "3.self_attn.q_proj.weight"]
        np.testing.assert_array_equal(qkv[256:512], q_proj[512:768])
        np.testing.assert_array_equal(qkv[2048:2304], q_proj[256:512])
        np.testing.assert_array_equal(qkv[1024:1536], hf[p + "3.self_attn.k_proj.weight"])
        # The router: one row for each expert, then the gate of the shared expert.
        np.testing.assert_array_equal(q.as_f32(read["layers.0.router"])[8], hf[p + "0.mlp.shared_expert_gate.weight"][0])
        # Expert 5 of layer 2: its gate rows, then its up rows.
        np.testing.assert_array_equal(q.as_f32(read["layers.2.experts_gate_up"])[5 * 256 : 6 * 256], hf[p + "2.mlp.experts.gate_up_proj"][5])


def table_entries(path):
    """The name and the 8 words after it (dtype, rank, dims, offset, bytes) of each tensor."""
    with open(path, "rb") as f:
        head = f.read(1 << 20)
    count, table = int.from_bytes(head[16:24], "little"), int.from_bytes(head[32:40], "little")
    entries = {}
    for i in range(count):
        entry = head[table + 128 * i : table + 128 * (i + 1)]
        entries[entry[:64].rstrip(b"\0").decode()] = np.frombuffer(entry[64:], dtype="<i8").tolist()
    return entries


class Qwen35MtpFiles(unittest.TestCase):
    """The weight file of the tiny Qwen3.5 MoE model with its MTP layer."""

    def setUp(self):
        self.hf = make_tiny_model.tiny_qwen35_model(mtp=True)
        self.config, self.tensors = convert.convert_tensors(q.config_from_json(make_tiny_model.QWEN35_MTP_CONFIG), self.hf)

    def test_the_other_tensors_keep_their_values_order_and_offsets(self):
        plain = make_tiny_model.tiny_qwen35_model()
        self.assertEqual(list(self.hf)[: len(plain)], list(plain))
        for name, (_, array) in plain.items():
            np.testing.assert_array_equal(self.hf[name][1], array, name)
        config, tensors = convert.convert_tensors(q.config_from_json(make_tiny_model.QWEN35_CONFIG), plain)
        self.assertEqual(config["mtp_layers"], 0)
        with tempfile.TemporaryDirectory() as directory:
            old, new = os.path.join(directory, "old.vxw"), os.path.join(directory, "new.vxw")
            q.write_weight_file(old, *q.quantize(config, tensors, "q4_0_q6"))
            q.write_weight_file(new, *q.quantize(self.config, self.tensors, "q4_0_q6"))
            old_entries, new_entries = table_entries(old), table_entries(new)
            self.assertEqual(list(new_entries)[: len(old_entries)], list(old_entries))
            # The longer table of the tiny model moves the data by one page of 16 KiB; that of
            # Qwen3.6-35B-A3B does not.
            start, shift = old_entries["embed"][6], new_entries["embed"][6] - old_entries["embed"][6]
            self.assertIn(shift, (0, q.ALIGNMENT))
            moved = {n: e[:6] + [e[6] + shift, e[7]] for n, e in old_entries.items()}
            self.assertEqual({n: new_entries[n] for n in old_entries}, moved)
            with open(old, "rb") as a, open(new, "rb") as b:
                a.seek(start)
                b.seek(start + shift)
                self.assertEqual(a.read(), b.read(os.path.getsize(old) - start))

    def test_the_mtp_layer_reads_back(self):
        config, tensors = q.quantize(self.config, self.tensors, "q4_0_q6")
        version, c, read = write_and_read("tiny-qwen35-mtp.vxw", config, tensors)
        self.assertEqual((version, c["mtp_layers"]), (2, 1))
        self.assertEqual(list(read), q.tensor_names(c))
        names = q.tensor_names(c)
        self.assertEqual(names[names.index("lm_head.scale") + 1 :][:4], ["mtp.embed_norm", "mtp.hidden_norm", "mtp.fc", "mtp.fc.scale"])
        self.assertEqual(names[-1], "mtp.final_norm")
        dtype = {name: d for name, (d, _) in read.items()}
        self.assertEqual((dtype["mtp.fc"], dtype["mtp.layers.0.qkv"], dtype["mtp.layers.0.experts_down"]), ("u4", "u4", "u4"))
        self.assertEqual((dtype["mtp.embed_norm"], dtype["mtp.layers.0.router"]), ("f32", "bf16"))
        self.assertEqual(read["mtp.fc.scale"][1].shape, (256, 512 // 32))
        self.assertEqual(read["mtp.layers.0.qkv.scale"][1].shape, (2 * 1024 + 2 * 512, 256 // 32))

    def test_the_bf16_mtp_layer_holds_the_hugging_face_tensors(self):
        _, _, read = write_and_read("tiny-qwen35-mtp.vxw", self.config, self.tensors)
        hf = {name: q.as_f32(entry) for name, entry in self.hf.items()}
        np.testing.assert_array_equal(q.as_f32(read["mtp.fc"]), hf["mtp.fc.weight"])
        np.testing.assert_array_equal(q.as_f32(read["mtp.embed_norm"]), hf["mtp.pre_fc_norm_embedding.weight"] + 1)
        np.testing.assert_array_equal(q.as_f32(read["mtp.hidden_norm"]), hf["mtp.pre_fc_norm_hidden.weight"] + 1)
        np.testing.assert_array_equal(q.as_f32(read["mtp.final_norm"]), hf["mtp.norm.weight"] + 1)
        np.testing.assert_array_equal(q.as_f32(read["mtp.layers.0.attn_norm"]), hf["mtp.layers.0.input_layernorm.weight"] + 1)
        qkv, q_proj = q.as_f32(read["mtp.layers.0.qkv"]), hf["mtp.layers.0.self_attn.q_proj.weight"]
        np.testing.assert_array_equal(qkv[256:512], q_proj[512:768])
        np.testing.assert_array_equal(qkv[2048:2304], q_proj[256:512])
        np.testing.assert_array_equal(q.as_f32(read["mtp.layers.0.router"])[8], hf["mtp.layers.0.mlp.shared_expert_gate.weight"][0])


class Qwen4Tests(unittest.TestCase):
    """Weight file v3 (arch 2, Qwen4 MoE), including native FP8-MoE + sharded PLE HF layout."""

    def setUp(self):
        self.hf = make_tiny_model.tiny_qwen4_model()
        self.config, self.tensors = convert.convert_tensors(q.config_from_json(make_tiny_model.QWEN4_CONFIG), self.hf)

    def test_bf16_and_fp8_moe_roundtrip(self):
        v, c, read = write_and_read("tiny-qwen4-bf16.vxw", self.config, self.tensors)
        self.assertEqual((v, c["arch"], c["weight_format"]), (3, 2, q.WEIGHT_FORMATS["bf16"]))
        self.assertEqual(read["layers.1.ple.multipliers"][0], "i64")
        self.assertEqual(read["layers.1.ple.ngram"][0], "bf16")

        c_fp8, t_fp8 = q.quantize(self.config, self.tensors, "fp8_moe")
        v2, c2, read2 = write_and_read("tiny-qwen4-fp8moe.vxw", c_fp8, t_fp8)
        self.assertEqual((v2, c2["arch"], c2["weight_format"]), (3, 2, q.WEIGHT_FORMATS["fp8_moe"]))
        self.assertEqual(read2["layers.0.experts_gate_up"][0], "f8e4m3")
        self.assertEqual(read2["layers.0.experts_down"][0], "f8e4m3")
        self.assertEqual(read2["layers.1.ple.ngram"][0], "f8e4m3")
        self.assertEqual(read2["layers.3.qkv"][0], "bf16")
        self.assertEqual(read2["lm_head"][0], "bf16")

    def test_sharded_native_fp8_hf_checkpoint_matches_quantized_fp8_moe(self):
        """Constructs a multi-shard HF folder with the exact tensor layout of Qwen/Qwen4-35B-A3B-FP8
        (per-expert FP8 weight + weight_scale_inv, sharded FP8 PLE ngram + BF16 weight_scale,
        quantization_config, plus ignored model.visual.* and mtp.* tensors) and checks convert.py."""
        c_ref, t_ref = q.quantize(self.config, self.tensors, "fp8_moe")
        with tempfile.TemporaryDirectory() as tmp:
            ref_path = os.path.join(tmp, "ref.vxw")
            q.write_weight_file(ref_path, c_ref, t_ref)
            _, ref_read = q.read_weight_file(ref_path)

            hf_dir = os.path.join(tmp, "hf_fp8")
            os.makedirs(hf_dir)
            hf_cfg = dict(make_tiny_model.QWEN4_CONFIG, quantization_config={"quant_method": "fp8", "weight_block_size": [128, 128]})
            with open(os.path.join(hf_dir, "config.json"), "w") as out:
                json.dump(hf_cfg, out)

            # Build native FP8 HF tensors from self.hf + ref_read's FP8 experts & PLE.
            src = "model.language_model."
            num_experts = c_ref["num_experts"]
            moe_inter = c_ref["moe_intermediate_size"]
            hidden = c_ref["hidden_size"]
            shard0, shard1 = {}, {}
            for name, entry in self.hf.items():
                if ".mlp.experts." in name or name.endswith("ngram_embedding.weight"):
                    continue
                shard0[name] = entry
            # Add ignored vision & MTP dummy tensors.
            shard0["model.visual.patch_embed.proj.weight"] = ("bf16", np.zeros((4, 4), dtype=np.uint16))
            shard0["mtp.fc_embedding.weight"] = ("bf16", np.zeros((4, 4), dtype=np.uint16))
            # Split per-expert FP8 weights and scales across shard1.
            for layer in range(c_ref["num_layers"]):
                gu = ref_read[f"layers.{layer}.experts_gate_up"][1].reshape(num_experts, 2 * moe_inter, hidden)
                gu_s = ref_read[f"layers.{layer}.experts_gate_up.scale"][1].reshape(num_experts, 2 * (moe_inter // 128), hidden // 128)
                dn = ref_read[f"layers.{layer}.experts_down"][1].reshape(num_experts, hidden, moe_inter)
                dn_s = ref_read[f"layers.{layer}.experts_down.scale"][1].reshape(num_experts, hidden // 128, moe_inter // 128)
                for e in range(num_experts):
                    p = f"{src}layers.{layer}.mlp.experts.{e}."
                    shard1[p + "gate_proj.weight"] = ("f8e4m3", gu[e, :moe_inter])
                    shard1[p + "gate_proj.weight_scale_inv"] = ("f32", gu_s[e, : moe_inter // 128])
                    shard1[p + "up_proj.weight"] = ("f8e4m3", gu[e, moe_inter:])
                    shard1[p + "up_proj.weight_scale_inv"] = ("f32", gu_s[e, moe_inter // 128 :])
                    shard1[p + "down_proj.weight"] = ("f8e4m3", dn[e])
                    shard1[p + "down_proj.weight_scale_inv"] = ("f32", dn_s[e])
            # Split PLE ngram into 4 shards + BF16 [1] weight_scale (matching HF FP8 checkpoint).
            ple_arr = ref_read["layers.1.ple.ngram"][1]
            ple_scale = ref_read["layers.1.ple.ngram.scale"][1]
            pe = f"{src}layers.1.ple.ple_embedding.ngram_embedding."
            chunks = np.array_split(ple_arr, 4, axis=0)
            for idx, ch in enumerate(chunks):
                shard1[f"{pe}shard_{idx}.weight"] = ("f8e4m3", ch)
            shard1[pe + "weight_scale"] = ("bf16", q.f32_to_bf16(ple_scale))

            # Write two safetensors shards + index.json.
            st_dtypes = {"bf16": "BF16", "f32": "F32", "f8e4m3": "F8_E4M3", "i64": "I64"}
            weight_map = {}
            for fname, mapping in [("model-00001-of-00002.safetensors", shard0), ("model-00002-of-00002.safetensors", shard1)]:
                header, offset = {}, 0
                for name, (dt, arr) in mapping.items():
                    weight_map[name] = fname
                    arr_c = np.ascontiguousarray(arr)
                    header[name] = {"dtype": st_dtypes[dt], "shape": list(arr_c.shape), "data_offsets": [offset, offset + arr_c.nbytes]}
                    offset += arr_c.nbytes
                text = json.dumps(header).encode()
                text += b" " * (-len(text) % 8)
                with open(os.path.join(hf_dir, fname), "wb") as out:
                    out.write(struct.pack("<Q", len(text)) + text)
                    for _, arr in mapping.values():
                        out.write(np.ascontiguousarray(arr).data)
            with open(os.path.join(hf_dir, "model.safetensors.index.json"), "w") as out:
                json.dump({"weight_map": weight_map}, out)

            conv_cfg, conv_tensors = convert.convert(hf_dir)
            conv_path = os.path.join(tmp, "conv.vxw")
            q.write_weight_file(conv_path, conv_cfg, conv_tensors)
            conv_c, conv_read = q.read_weight_file(conv_path)
            self.assertEqual(conv_c, c_ref)
            self.assertEqual(list(conv_read), list(ref_read))
            for name in ref_read:
                if name == "layers.1.ple.ngram.scale":
                    # HF stores weight_scale as BF16 [1], widened back to f32.
                    np.testing.assert_allclose(conv_read[name][1], ref_read[name][1], rtol=1e-2)
                else:
                    self.assertEqual(conv_read[name][0], ref_read[name][0], name)
                    np.testing.assert_array_equal(conv_read[name][1], ref_read[name][1], name)

    def test_qwen38_flash_q4_q6_from_bf16_and_from_native_fp8_hf_folder(self):
        """Exercises qwen4_exp (Qwen3.8-Flash-Next) with 512 experts, top-10 routing, chat_template=1,
        and verifies converting a sharded native FP8-MoE HF folder directly to q4_0_q6."""
        hf_cfg_base = make_tiny_model.QWEN38_FLASH_CONFIG
        hf_bf16 = make_tiny_model.tiny_qwen4_model(make_tiny_model.QWEN38_FLASH_TEXT_CONFIG)
        cfg_bf16, t_bf16 = convert.convert_tensors(q.config_from_json(hf_cfg_base), hf_bf16)
        self.assertEqual((cfg_bf16["arch"], cfg_bf16["chat_template"], cfg_bf16["num_experts"], cfg_bf16["experts_per_token"]), (2, 1, 512, 10))

        # 1. BF16 -> q4_0_q6 roundtrip.
        c_q4, t_q4 = q.quantize(cfg_bf16, t_bf16, "q4_0_q6")
        v, c_read, read_q4 = write_and_read("tiny-qwen38-q4-q6.vxw", c_q4, t_q4)
        self.assertEqual((v, c_read["arch"], c_read["weight_format"], c_read["chat_template"]), (3, 2, q.WEIGHT_FORMATS["q4_0_q6"], 1))
        self.assertEqual((c_read["num_experts"], c_read["experts_per_token"]), (512, 10))
        self.assertEqual(read_q4["layers.0.experts_gate_up"][0], "u4")
        self.assertEqual(read_q4["layers.0.experts_gate_up.scale"][0], "f16")
        self.assertEqual(read_q4["layers.0.experts_down"][0], "u4")
        self.assertEqual(read_q4["layers.0.linear_in"][0], "u4")
        self.assertEqual(read_q4["layers.1.qkv"][0], "u4")
        self.assertEqual(read_q4["layers.1.ple.ngram"][0], "f8e4m3")
        self.assertEqual(read_q4["layers.1.ple.key_proj"][0], "u4")
        self.assertEqual(read_q4["lm_head"][0], "u4")
        self.assertEqual(read_q4["lm_head.high"][0], "u2")
        self.assertEqual(read_q4["lm_head.scale"][0], "f16")

        # 2. Native sharded FP8-MoE HF checkpoint -> direct q4_0_q6 conversion (small expert count for fast shard I/O).
        small_text = dict(make_tiny_model.QWEN38_FLASH_TEXT_CONFIG, num_experts=8, num_experts_per_tok=4)
        small_cfg = dict(hf_cfg_base, text_config=small_text)
        small_hf = make_tiny_model.tiny_qwen4_model(small_text)
        sc, st = convert.convert_tensors(q.config_from_json(small_cfg), small_hf)
        c_fp8, t_fp8 = q.quantize(sc, st, "fp8_moe")
        with tempfile.TemporaryDirectory() as tmp:
            fp8_path = os.path.join(tmp, "fp8.vxw")
            q.write_weight_file(fp8_path, c_fp8, t_fp8)
            _, fp8_read = q.read_weight_file(fp8_path)

            hf_dir = os.path.join(tmp, "hf_qwen38_fp8")
            os.makedirs(hf_dir)
            hf_fp8_cfg = dict(small_cfg, quantization_config={"quant_method": "fp8", "weight_block_size": [128, 128]})
            with open(os.path.join(hf_dir, "config.json"), "w") as out:
                json.dump(hf_fp8_cfg, out)

            src = "model.language_model."
            num_experts = c_fp8["num_experts"]
            moe_inter = c_fp8["moe_intermediate_size"]
            hidden = c_fp8["hidden_size"]
            shard0, shard1 = {}, {}
            for name, entry in small_hf.items():
                if ".mlp.experts." in name or name.endswith("ngram_embedding.weight"):
                    continue
                shard0[name] = entry
            for layer in range(c_fp8["num_layers"]):
                gu = fp8_read[f"layers.{layer}.experts_gate_up"][1].reshape(num_experts, 2 * moe_inter, hidden)
                gu_s = fp8_read[f"layers.{layer}.experts_gate_up.scale"][1].reshape(num_experts, 2 * (moe_inter // 128), hidden // 128)
                dn = fp8_read[f"layers.{layer}.experts_down"][1].reshape(num_experts, hidden, moe_inter)
                dn_s = fp8_read[f"layers.{layer}.experts_down.scale"][1].reshape(num_experts, hidden // 128, moe_inter // 128)
                for e in range(num_experts):
                    p = f"{src}layers.{layer}.mlp.experts.{e}."
                    shard1[p + "gate_proj.weight"] = ("f8e4m3", gu[e, :moe_inter])
                    shard1[p + "gate_proj.weight_scale_inv"] = ("f32", gu_s[e, : moe_inter // 128])
                    shard1[p + "up_proj.weight"] = ("f8e4m3", gu[e, moe_inter:])
                    shard1[p + "up_proj.weight_scale_inv"] = ("f32", gu_s[e, moe_inter // 128 :])
                    shard1[p + "down_proj.weight"] = ("f8e4m3", dn[e])
                    shard1[p + "down_proj.weight_scale_inv"] = ("f32", dn_s[e])
            ple_arr = fp8_read["layers.1.ple.ngram"][1]
            ple_scale = fp8_read["layers.1.ple.ngram.scale"][1]
            pe = f"{src}layers.1.ple.ple_embedding.ngram_embedding."
            for idx, ch in enumerate(np.array_split(ple_arr, 4, axis=0)):
                shard1[f"{pe}shard_{idx}.weight"] = ("f8e4m3", ch)
            shard1[pe + "weight_scale"] = ("bf16", q.f32_to_bf16(ple_scale))

            st_dtypes = {"bf16": "BF16", "f32": "F32", "f8e4m3": "F8_E4M3", "i64": "I64"}
            weight_map = {}
            for fname, mapping in [("model-00001-of-00002.safetensors", shard0), ("model-00002-of-00002.safetensors", shard1)]:
                header, offset = {}, 0
                for name, (dt, arr) in mapping.items():
                    weight_map[name] = fname
                    arr_c = np.ascontiguousarray(arr)
                    header[name] = {"dtype": st_dtypes[dt], "shape": list(arr_c.shape), "data_offsets": [offset, offset + arr_c.nbytes]}
                    offset += arr_c.nbytes
                text = json.dumps(header).encode()
                text += b" " * (-len(text) % 8)
                with open(os.path.join(hf_dir, fname), "wb") as out:
                    out.write(struct.pack("<Q", len(text)) + text)
                    for _, arr in mapping.values():
                        out.write(np.ascontiguousarray(arr).data)
            with open(os.path.join(hf_dir, "model.safetensors.index.json"), "w") as out:
                json.dump({"weight_map": weight_map}, out)

            conv_cfg, conv_tensors = convert.convert(hf_dir)
            conv_cfg, conv_tensors = q.quantize(conv_cfg, conv_tensors, "q4_0_q6")
            out_path = os.path.join(tmp, "qwen38-from-fp8-q4q6.vxw")
            q.write_weight_file(out_path, conv_cfg, conv_tensors)
            got_c, got_read = q.read_weight_file(out_path)
            self.assertEqual((got_c["weight_format"], got_c["chat_template"]), (q.WEIGHT_FORMATS["q4_0_q6"], 1))
            # Native FP8 PLE shards must be preserved byte-for-byte untouched!
            self.assertEqual(got_read["layers.1.ple.ngram"][0], "f8e4m3")
            np.testing.assert_array_equal(got_read["layers.1.ple.ngram"][1], ple_arr)
            # Experts must match dequantizing FP8 experts and quantizing to Q4_0!
            ref_gu_f32 = q.widen(fp8_read, "layers.0.experts_gate_up")
            ref_codes, ref_scales = q.quantize_q4_0(ref_gu_f32)
            np.testing.assert_array_equal(got_read["layers.0.experts_gate_up"][1], ref_codes)
            np.testing.assert_array_equal(got_read["layers.0.experts_gate_up.scale"][1], ref_scales)
            # lm_head must match 6-bit quantization of BF16 lm_head!
            low, high, scales = q.quantize_q6_0(q.as_f32(small_hf["lm_head.weight"]))
            np.testing.assert_array_equal(got_read["lm_head"][1], low)
            np.testing.assert_array_equal(got_read["lm_head.high"][1], high)
            np.testing.assert_array_equal(got_read["lm_head.scale"][1], scales)


if __name__ == "__main__":
    unittest.main()
