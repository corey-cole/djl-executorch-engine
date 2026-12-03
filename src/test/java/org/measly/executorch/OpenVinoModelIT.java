package org.measly.executorch;

import static org.junit.jupiter.api.Assertions.assertEquals;

import ai.djl.Model;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.measly.executorch.engine.EtEngine;

@Tag("openvino")
class OpenVinoModelIT {

    private static final Path DIR = Paths.get("src/test/resources/models/openvino");

    private static float[] readFloats(Path p) throws Exception {
        ByteBuffer bb = ByteBuffer.wrap(Files.readAllBytes(p)).order(ByteOrder.LITTLE_ENDIAN);
        float[] out = new float[bb.remaining() / Float.BYTES];
        bb.asFloatBuffer().get(out);
        return out;
    }

    @Test
    void delegatedModelMatchesTheEagerGolden() throws Exception {
        TestSupport.assumeOpenVinoBundleAvailable();

        float[] in = readFloats(DIR.resolve("in.bin"));
        float[] golden = readFloats(DIR.resolve("out.bin"));

        try (Model model = Model.newInstance("openvino_tiny", "ExecuTorch")) {
            model.load(DIR, "openvino_tiny");
            // Reported, not asserted: the host's OWN OpenVINO default, which is no longer what this
            // model computes in (see the tolerance comment below). It records whether the run landed
            // on bf16 hardware, the one host where the delegate's f32 pin is doing real work. Printed
            // AFTER load: before it, nothing has extracted the bundle, resolvedLibPath() is null, and
            // the accessor would report "unavailable" -- recording nothing about the run that follows.
            System.out.println("OpenVINO host default precision (the delegate computes this model in f32): "
                    + EtEngine.openVinoInferencePrecision());
            try (NDManager manager = NDManager.newBaseManager("ExecuTorch");
                    NDList inputs = new NDList(manager.create(in, new Shape(1, in.length)));
                    NDList outputs = model.getBlock().forward(null, inputs, false)) {
                float[] actual = outputs.singletonOrThrow().toFloatArray();
                assertEquals(golden.length, actual.length);
                for (int i = 0; i < golden.length; i++) {
                    // atol=1e-2, now deliberately conservative. Before ExecuTorch 1.6.0 OpenVINO
                    // picked the precision from the CPU it landed on: bf16 on avx512_bf16/AMX
                    // hardware (~2.5e-3 from this f32 eager golden), f32 elsewhere (~6e-8), so a
                    // tighter bound asserted which machine CI allocated and failed at random
                    // (ea393da in executorch-runtime-dist). From 1.6.0 the delegate sets
                    // INFERENCE_PRECISION_HINT at import -- the program's inference_precision, else
                    // f32 -- and this fixture was lowered with only a device spec, so it computes
                    // in f32 on every host. A tighter bound would now be honest, but it is only
                    // proven where it matters, on bf16 hardware, which CI does not guarantee. The
                    // loose bound still catches zeros, garbage, or the wrong model, which are
                    // orders of magnitude out.
                    assertEquals(golden[i], actual[i], 1e-2, "element " + i);
                }
            }
        }
    }
}
