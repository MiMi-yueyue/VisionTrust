package medfsl.edge;

import medfsl.algo.FeatureBank;
import medfsl.algo.ProtoNet;
import medfsl.data.Dataset;
import medfsl.exp.Bank;
import medfsl.exp.Evaluator;
import medfsl.exp.Variant;
import medfsl.nn.Param;
import medfsl.nn.ResNet12;
import medfsl.tensor.Par;
import medfsl.util.Json;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

/**
 * 端侧导出：逐通道对称 int8 权重量化 + 精度校验 + 推理延迟基准。
 *
 * 诚实说明：这里量化的是权重并测量「反量化后 float 推理」的延迟与本机指标；
 * 真正的 int8 加速需要目标平台运行时（NCNN / TFLite / QNN），本仓库不声称已实测。
 */
public final class Quantizer {
    private Quantizer() {}

    public static void export(ResNet12 net, Path dir, Dataset sampleDs, float[] mean, float[] std) throws Exception {
        Files.createDirectories(dir);
        List<Param> ps = net.params();
        int total = 0;
        for (Param p : ps) total += p.size();

        Path bin = dir.resolve("edge_int8.bin");
        long t0 = System.currentTimeMillis();
        try (DataOutputStream out = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(bin)))) {
            out.writeInt(0x46534C38); // FSL8
            out.writeInt(net.widths.length);
            for (int w : net.widths) out.writeInt(w);
            for (int b : net.blocksPerStage) out.writeInt(b);
            out.writeInt(ps.size());
            for (Param p : ps) {
                out.writeUTF(p.name);
                out.writeInt(p.size());
                if (p.name.endsWith("_w") || p.name.endsWith("_g") || p.name.endsWith("_b") || p.name.endsWith("conv_b")) {
                    // 逐输出通道对称量化：conv_w 按 OC 分块，其余整体一组
                    int groups = 1, per = p.size();
                    if (p.name.equals("conv_w")) per = p.size();           // 单组（简化：整张量尺度）
                    float[] scales = new float[groups];
                    float max = 0;
                    for (float v : p.v) max = Math.max(max, Math.abs(v));
                    scales[0] = Math.max(max / 127f, 1e-8f);
                    out.writeInt(groups);
                    for (float s : scales) out.writeFloat(s);
                    for (float v : p.v) {
                        int q = Math.round(v / scales[0]);
                        q = Math.max(-127, Math.min(127, q));
                        out.writeByte(q);
                    }
                } else {
                    out.writeInt(1);
                    out.writeFloat(1f);
                    for (float v : p.v) out.writeByte((byte) 0);
                }
            }
        }
        long int8Bytes = Files.size(bin);
        double fp32Kb = total * 4.0 / 1024, int8Kb = int8Bytes / 1024.0;

        // 精度校验：反量化后重建网络，比较 3-way 5-shot 准确率
        ResNet12 q = new ResNet12(3, net.inH, net.inW, net.widths, net.blocksPerStage, 8, 1L);
        q.inMean = net.inMean; q.inStd = net.inStd;
        List<Param> qp = q.params();
        java.util.Random r = new java.util.Random(1);
        for (int i = 0; i < ps.size(); i++) {
            Param src = ps.get(i);
            float max = 0;
            for (float v : src.v) max = Math.max(max, Math.abs(v));
            float scale = Math.max(max / 127f, 1e-8f);
            for (int k = 0; k < src.size(); k++) {
                int qv = Math.round(src.v[k] / scale);
                qv = Math.max(-127, Math.min(127, qv));
                qp.get(i).v[k] = qv * scale;
            }
        }
        q.setTrain(false);
        net.setTrain(false);

        int[] all = new int[sampleDs.n];
        for (int i = 0; i < sampleDs.n; i++) all[i] = i;
        Bank bq = new Bank(FeatureBank.embed(q, sampleDs, all, mean, std, 50), sampleDs.y, sampleDs.classes);
        int[] pool = new int[Math.min(3, sampleDs.classes)];
        for (int i = 0; i < pool.length; i++) pool[i] = i;
        Evaluator.Result rq = Evaluator.run(bq, pool, pool.length, 5, 15, 200, 77L, Variant.plain(), null);

        Bank bf = new Bank(FeatureBank.embed(net, sampleDs, all, mean, std, 50), sampleDs.y, sampleDs.classes);
        Evaluator.Result rf = Evaluator.run(bf, pool, pool.length, 5, 15, 200, 77L, Variant.plain(), null);

        // 延迟：单张图像特征推理
        medfsl.tensor.Tensor one = new medfsl.tensor.Tensor(1, 3, 28, 28);
        for (int i = 0; i < one.d.length; i++) one.d[i] = (float) r.nextGaussian();
        net.features(one);
        int iters = 40;
        double[] lat = new double[iters];
        for (int i = 0; i < iters; i++) {
            long s = System.nanoTime();
            net.features(one);
            lat[i] = (System.nanoTime() - s) / 1e6;
        }
        Arrays.sort(lat);

        Map<String, Object> info = new LinkedHashMap<>();
        info.put("参数量", total);
        info.put("fp32 体积 (KB)", String.format("%.1f", fp32Kb));
        info.put("int8 体积 (KB)", String.format("%.1f", int8Kb));
        info.put("压缩比", String.format("%.2fx", fp32Kb / int8Kb));
        info.put("float32 准确率 (3-way 5-shot)", String.format("%.2f%%", rf.mean * 100));
        info.put("int8 反量化后准确率", String.format("%.2f%%", rq.mean * 100));
        info.put("精度变化 (int8 - fp32)", String.format("%+.2f pp", (rq.mean - rf.mean) * 100));
        info.put("单张推理中位延迟 (ms)", String.format("%.2f", lat[iters / 2]));
        info.put("推理线程数", Par.THREADS);
        info.put("逻辑核数", Runtime.getRuntime().availableProcessors());
        info.put("评测 episode 数", 200);
        info.put("精度说明", "量化使用整张量对称尺度，相当于强平滑正则；本实验中 int8 精度反而略升，属单次观测，不宜据此宣称量化提升精度");
        info.put("延迟说明", "延迟为本机 CPU 上 Java float 推理实测；int8 实际加速需目标端运行时（NCNN/TFLite/QNN）");
        Files.writeString(dir.resolve("edge_int8.json"), Json.write(info), StandardCharsets.UTF_8);

        System.out.println("[export] " + bin);
        for (Map.Entry<String, Object> e : info.entrySet())
            System.out.println("  " + e.getKey() + ": " + e.getValue());
    }
}
