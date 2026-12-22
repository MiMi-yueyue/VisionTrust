package medfsl.exp;

import medfsl.algo.Calibrator;
import medfsl.algo.FeatureBank;
import medfsl.data.Dataset;
import medfsl.nn.ResNet12;
import medfsl.tensor.Par;
import medfsl.util.Json;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;

/** 实验编排：训练多个骨干 → 缓存特征 → 评测/消融 → 结果落盘。 */
public final class Runner {

    public static final int[] WIDTHS = {16, 32, 64, 128};
    public static final int[] BLOCKS = {1, 2, 2, 2};

    final Path root, dataPath, resultsDir, modelsDir;
    final boolean quick = Boolean.getBoolean("fsl.quick");
    final boolean evalOnly = Boolean.getBoolean("fsl.evalonly");
    final Consumer<String> log = s -> { System.out.println(s); System.out.flush(); };

    Setup setup;
    Dataset base, valBase;

    public Runner(Path root, Path dataPath, Path resultsDir, Path modelsDir) {
        this.root = root;
        this.dataPath = dataPath;
        this.resultsDir = resultsDir;
        this.modelsDir = modelsDir;
    }

    public void runAll() throws Exception {
        long t0 = System.currentTimeMillis();
        log.accept("[run] 载入数据 " + dataPath);
        setup = Setup.load(dataPath);
        base = setup.trainBase();
        valBase = setup.valBase();
        log.accept("[run] " + setup.summary());
        log.accept("[run] 基类训练集 " + base.n + " 张，验证集 " + valBase.n + " 张");

        int trainEpisodes = quick ? 25 : 90;
        int mamlEpisodes = quick ? 15 : 36;
        int ceSteps = quick ? 40 : 130;
        int evalEpisodes = quick ? 60 : 300;
        int ablateEpisodes = quick ? 40 : 150;

        Map<String, ResNet12> nets = new LinkedHashMap<>();
        Map<String, Object> trainInfo = new LinkedHashMap<>();

        if (evalOnly) {
            log.accept("[run] evalonly 模式：直接载入 models/*.bin，不重新训练");
            for (String k : new String[]{"ce", "proto", "maml", "ours"}) {
                ResNet12 n = ModelIO.load(modelsDir.resolve(k + ".bin"));
                n.setTrain(false);
                nets.put(k, n);
                log.accept("  载入 " + k + ".bin  参数 " + n.paramCount());
            }
            Map<String, Object> prev = previousTrainingInfo();
            if (prev != null) trainInfo.putAll(prev);
        } else {
            // 1) ProtoNet 骨干（无对齐正则）
            ResNet12 protoNet = newNet(11L);
            log.accept("\n[train] ProtoNet 骨干：episodes=" + trainEpisodes);
            Trainer.Cfg c1 = new Trainer.Cfg();
            c1.episodes = trainEpisodes; c1.lambdaAlign = 0; c1.seed = 11L;
            Trainer.Stats s1 = Trainer.trainProto(protoNet, base, setup.basePool, setup.mean, setup.std, c1, valBase, log);
            nets.put("proto", protoNet);
            trainInfo.put("proto", curveOf(s1));
            ModelIO.save(protoNet, modelsDir.resolve("proto.bin"), setup.mean, setup.std, "proto");

            // 2) 本方案骨干（CE + 分布对齐正则）
            ResNet12 ours = newNet(11L);
            log.accept("\n[train] 本方案骨干：episodes=" + trainEpisodes + "，λ_align=0.5");
            Trainer.Cfg c2 = new Trainer.Cfg();
            c2.episodes = trainEpisodes; c2.lambdaAlign = 0.5; c2.seed = 11L;
            Trainer.Stats s2 = Trainer.trainProto(ours, base, setup.basePool, setup.mean, setup.std, c2, valBase, log);
            nets.put("ours", ours);
            trainInfo.put("ours", curveOf(s2));
            ModelIO.save(ours, modelsDir.resolve("ours.bin"), setup.mean, setup.std, "ours");

            // 3) 普通 ResNet12（基类监督分类 + 线性探针）
            ResNet12 ce = newNet(11L);
            log.accept("\n[train] Baseline 骨干：基类交叉熵，steps=" + ceSteps);
            Trainer.Cfg c3 = new Trainer.Cfg();
            c3.episodes = ceSteps; c3.seed = 11L;
            Trainer.Stats s3 = Trainer.trainClassifier(ce, base, setup.mean, setup.std, c3, valBase, log);
            nets.put("ce", ce);
            trainInfo.put("ce", curveOf(s3));
            ModelIO.save(ce, modelsDir.resolve("ce.bin"), setup.mean, setup.std, "ce");

            // 4) FOMAML
            ResNet12 maml = newNet(11L);
            log.accept("\n[train] FOMAML：episodes=" + mamlEpisodes);
            Trainer.Cfg c4 = new Trainer.Cfg();
            c4.episodes = mamlEpisodes; c4.seed = 11L; c4.lr = 5e-4;
            Trainer.Stats s4 = Trainer.trainFomaml(maml, base, setup.basePool, setup.mean, setup.std, c4, valBase, log);
            nets.put("maml", maml);
            trainInfo.put("maml", curveOf(s4));
            ModelIO.save(maml, modelsDir.resolve("maml.bin"), setup.mean, setup.std, "maml");
        }

        evaluate(nets, trainInfo, trainEpisodes, mamlEpisodes, ceSteps, evalEpisodes, ablateEpisodes, t0);
    }

    void evaluate(Map<String, ResNet12> nets, Map<String, Object> trainInfo,
                  int trainEpisodes, int mamlEpisodes, int ceSteps, int evalEpisodes, int ablateEpisodes,
                  long t0) throws IOException {
        log.accept("\n[eval] 缓存特征（新类干净 / 新类漂移 / 基类干净）");
        Dataset novelClean = setup.testNovel();
        Dataset novelShift = Transforms.applyAcquisitionShift(novelClean, 0.82, 1.35, 0.06, 0.04, 20241129L);
        Dataset baseTest = setup.testBase();
        int nNovel = setup.novelPool.length;
        int nBase = Math.min(5, setup.basePool.length);
        int[] novelLocal = range(nNovel), baseLocal = range(nBase);

        Map<String, Object> results = new LinkedHashMap<>();
        results.put("meta", meta(trainEpisodes, mamlEpisodes, ceSteps, evalEpisodes));
        results.put("training", trainInfo);

        List<Object> mainRows = new ArrayList<>();
        List<Object> ablationRows = new ArrayList<>();
        List<Object> probeRows = new ArrayList<>();
        Map<String, Object> drift = new LinkedHashMap<>();

        for (String key : new String[]{"ce", "proto", "maml", "ours"}) {
            ResNet12 net = nets.get(key);
            net.setTrain(false);
            Bank bn = bank(net, novelClean);
            Bank bs = bank(net, novelShift);
            Bank bb = bank(net, baseTest);
            Calibrator cal = new Calibrator(embedBase(net), false);
            log.accept(String.format("[eval] %-5s 漂移任务/基类尺度比 = %.3f", key, scaleRatio(bn, cal, 40)));

            for (Variant v : mainVariants()) {
                Evaluator.Result r1 = Evaluator.run(bn, novelLocal, nNovel, 5, 15, evalEpisodes, 1001L, v, cal);
                Evaluator.Result r2 = Evaluator.run(bs, novelLocal, nNovel, 5, 15, evalEpisodes, 1002L, v, cal);
                Evaluator.Result r3 = Evaluator.run(bb, baseLocal, nBase, 5, 10, evalEpisodes, 1003L, v, cal);
                mainRows.add(row(key, v, "P1_新类_干净", r1));
                mainRows.add(row(key, v, "P2_新类_漂移", r2));
                mainRows.add(row(key, v, "P3_基类_干净", r3));
                log.accept(String.format("  %-5s %-22s P1=%.4f P2=%.4f P3=%.4f", key, v.name, r1.mean, r2.mean, r3.mean));
            }
            probeRows.add(probeRow(key, "P1_新类_干净", bn, 3, 5, 15, ablateEpisodes, 1001L));
            probeRows.add(probeRow(key, "P2_新类_漂移", bs, 3, 5, 15, ablateEpisodes, 1002L));
            probeRows.add(probeRow(key, "P3_基类_干净", bb, 5, 5, 10, ablateEpisodes, 1003L));

            if (key.equals("ours")) {
                log.accept("  [ablation] 校准超参扫描（P2 漂移协议）");
                for (double a : new double[]{0, 0.2, 0.4, 0.6, 0.8, 1.0}) {
                    Variant v = Variant.calib(a, 0.3);
                    v.name = "MVC α=" + String.format("%.1f", a);
                    Evaluation e1 = evalBoth(bs, bn, cal, v, ablateEpisodes);
                    ablationRows.add(ablRow("α", a, e1, v));
                }
                for (double b : new double[]{0, 0.2, 0.4, 0.6, 1.0}) {
                    Variant v = Variant.calib(0.4, b);
                    v.name = "MVC β=" + String.format("%.1f", b);
                    Evaluation e1 = evalBoth(bs, bn, cal, v, ablateEpisodes);
                    ablationRows.add(ablRow("β", b, e1, v));
                }
                for (int it : new int[]{0, 1, 2, 3, 4}) {
                    Variant v = Variant.full(0.4, 0.3, it, 0.4f);
                    v.name = "PAU 迭代=" + it;
                    Evaluation e1 = evalBoth(bs, bn, cal, v, ablateEpisodes);
                    ablationRows.add(ablRow("PAU", it, e1, v));
                }
                for (double lam : new double[]{0.2, 0.4, 0.6, 0.8, 1.0}) {
                    Variant v = Variant.full(0.4, 0.3, 2, (float) lam);
                    v.name = "PAU λ=" + String.format("%.1f", lam);
                    Evaluation e1 = evalBoth(bs, bn, cal, v, ablateEpisodes);
                    ablationRows.add(ablRow("PAUλ", lam, e1, v));
                }
                Variant pd = Variant.full(0.4, 0.3, 2, 0.4f);
                pd.perDim = true; pd.name = "逐维校准";
                Evaluation e1 = evalBoth(bs, bn, cal, pd, ablateEpisodes);
                ablationRows.add(ablRow("perDim", 1, e1, pd));
            }
            drift.put(key, Map.of("novel_scale_ratio", scaleRatio(bn, cal, 40)));
        }

        results.put("main", mainRows);
        results.put("probe", probeRows);
        results.put("ablation", ablationRows);

        log.accept("\n[result] 主结果（均值 ± 95%CI）");
        for (Object o : mainRows) {
            @SuppressWarnings("unchecked") Map<String, Object> m = (Map<String, Object>) o;
            log.accept(String.format("  %-5s %-20s %-12s %.4f ± %.4f",
                    m.get("backbone"), m.get("variant"), m.get("protocol"), m.get("mean"), m.get("ci95")));
        }

        Files.createDirectories(resultsDir);
        Path out = resultsDir.resolve("results.json");
        Map<String, Object> root = new LinkedHashMap<>(results);
        root.put("drift", drift);
        root.put("elapsed_sec", (System.currentTimeMillis() - t0) / 1000.0);
        root.put("evalonly", evalOnly);
        Files.writeString(out, Json.write(root), StandardCharsets.UTF_8);
        log.accept("\n[result] 写入 " + out + "  总耗时 " + (System.currentTimeMillis() - t0) / 1000 + "s");
        writeCsv(out.getParent().resolve("main.csv"), mainRows);
    }

    public void exportOnly() throws Exception {
        setup = Setup.load(dataPath);
        Path p = modelsDir.resolve("ours.bin");
        if (!Files.exists(p)) throw new IllegalStateException("缺少已训练权重: " + p);
        ResNet12 net = ModelIO.load(p);
        net.setTrain(false);
        medfsl.edge.Quantizer.export(net, modelsDir, setup.testNovel(), setup.mean, setup.std);
    }

    // ---------- 辅助 ----------
    ResNet12 newNet(long seed) {
        ResNet12 net = new ResNet12(3, base.h, base.w, WIDTHS, BLOCKS, 8, seed);
        net.inMean = setup.mean; net.inStd = setup.std;
        log.accept("  参数量 = " + net.paramCount());
        return net;
    }

    Bank bank(ResNet12 net, Dataset ds) {
        int[] all = new int[ds.n];
        for (int i = 0; i < ds.n; i++) all[i] = i;
        return new Bank(FeatureBank.embed(net, ds, all, setup.mean, setup.std, 50), ds.y, ds.classes);
    }

    float[][] embedBase(ResNet12 net) {
        int n = Math.min(800, base.n);
        java.util.Random r = new java.util.Random(31);
        int[] pick = new int[n];
        for (int i = 0; i < n; i++) pick[i] = r.nextInt(base.n);
        return FeatureBank.embed(net, base, pick, setup.mean, setup.std, 50);
    }

    static int[] range(int n) { int[] a = new int[n]; for (int i = 0; i < n; i++) a[i] = i; return a; }

    static int[] allIdx(int n) {
        int[] a = new int[n];
        for (int i = 0; i < n; i++) a[i] = i;
        return a;
    }

    static List<Variant> mainVariants() {
        Variant v1 = Variant.plain();
        Variant v2 = Variant.calib(0.4, 0.3);
        Variant v3 = new Variant("ProtoNet+PAU");
        v3.pau = true;
        Variant v4 = Variant.full(0.4, 0.3, 2, 0.4f);
        return List.of(v1, v2, v3, v4);
    }

    static final class Evaluation {
        Evaluator.Result clean, shift;
    }

    Evaluation evalBoth(Bank shiftBank, Bank cleanBank, Calibrator cal, Variant v, int eps) {
        Evaluation e = new Evaluation();
        e.shift = Evaluator.run(shiftBank, range(shiftBank.classes), Math.min(3, shiftBank.classes), 5, 15, eps, 1002L, v, cal);
        e.clean = Evaluator.run(cleanBank, range(cleanBank.classes), Math.min(3, cleanBank.classes), 5, 15, eps, 1001L, v, cal);
        return e;
    }

    static Map<String, Object> row(String backbone, Variant v, String protocol, Evaluator.Result r) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("backbone", backbone);
        m.put("variant", v.name);
        m.put("protocol", protocol);
        m.put("mean", round(r.mean));
        m.put("std", round(r.std));
        m.put("ci95", round(r.ci95));
        m.put("episodes", r.episodes);
        m.put("drift_ratio", round(r.driftRatio));
        return m;
    }

    Map<String, Object> probeRow(String backbone, String protocol, Bank bank, int nWay, int k,
                                 int q, int eps, long seed) {
        java.util.Random rnd = new java.util.Random(seed);
        double acc = 0;
        for (int i = 0; i < eps; i++) {
            Bank.Ep e = Bank.sample(bank, range(bank.classes),
                    nWay, k, q, rnd);
            acc += LinearProbe.accuracy(bank.take(e.supIdx), e.supLab, bank.take(e.qryIdx), e.qryLab,
                    nWay, 120, 0.05, 1e-3);
        }
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("backbone", backbone);
        m.put("protocol", protocol);
        m.put("mean", round(acc / eps));
        m.put("episodes", eps);
        return m;
    }

    static Map<String, Object> ablRow(String kind, double value, Evaluation e, Variant v) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("kind", kind);
        m.put("value", value);
        m.put("variant", v.name);
        m.put("clean", round(e.clean.mean));
        m.put("shift", round(e.shift.mean));
        m.put("shift_ci95", round(e.shift.ci95));
        m.put("episodes", e.shift.episodes);
        return m;
    }

    static Map<String, Object> curveOf(Trainer.Stats s) {
        Map<String, Object> m = new LinkedHashMap<>();
        List<Double> loss = new ArrayList<>();
        int stride = Math.max(1, s.lossCurve.length / 60);
        for (int i = 0; i < s.lossCurve.length; i += stride) loss.add(round(s.lossCurve[i]));
        m.put("loss", loss);
        m.put("loss_stride", stride);
        if (s.valCurve != null && s.valCurve.length > 0) {
            List<Double> v = new ArrayList<>();
            for (double d : s.valCurve) v.add(round(d));
            m.put("val", v);
        }
        return m;
    }

    Map<String, Object> previousTrainingInfo() {
        try {
            Path p = resultsDir.resolve("results.json");
            if (!Files.exists(p)) return null;
            @SuppressWarnings("unchecked")
            Map<String, Object> prev = (Map<String, Object>) Json.parse(Files.readString(p, StandardCharsets.UTF_8));
            @SuppressWarnings("unchecked")
            Map<String, Object> tr = (Map<String, Object>) prev.get("training");
            return tr;
        } catch (Exception e) {
            return null;
        }
    }

    Map<String, Object> meta(int trainEp, int mamlEp, int ceSteps, int evalEp) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("dataset", "BloodMNIST (MedMNIST v2, 28x28, 8 类血液细胞)");
        m.put("base_classes", new int[]{0, 1, 2, 3, 4});
        m.put("novel_classes", new int[]{5, 6, 7});
        m.put("class_names", Setup.BLOOD_CLASSES);
        m.put("widths", WIDTHS);
        m.put("blocks", BLOCKS);
        m.put("train_episodes", trainEp);
        m.put("maml_episodes", mamlEp);
        m.put("ce_steps", ceSteps);
        m.put("eval_episodes", evalEp);
        m.put("threads", Par.THREADS);
        m.put("quick", quick);
        m.put("evalonly", evalOnly);
        m.put("java", System.getProperty("java.version"));
        m.put("os", System.getProperty("os.name") + " " + System.getProperty("os.arch"));
        m.put("cores", Runtime.getRuntime().availableProcessors());
        m.put("timestamp", java.time.LocalDateTime.now().toString());
        return m;
    }

    static double round(double v) { return Math.round(v * 10000.0) / 10000.0; }

    static double scaleRatio(Bank bank, Calibrator cal, int eps) {
        java.util.Random rnd = new java.util.Random(5);
        double s = 0;
        for (int i = 0; i < eps; i++) {
            Bank.Ep e = Bank.sample(bank, range(Math.min(3, bank.classes)), 3, 5, 15, rnd);
            float[][] sup = bank.take(e.supIdx);
            s += cal.taskScale(sup) / cal.scaleBase;
        }
        return s / eps;
    }

    static void writeCsv(Path p, List<Object> rows) throws IOException {
        StringBuilder sb = new StringBuilder("backbone,variant,protocol,mean,std,ci95,episodes\n");
        for (Object o : rows) {
            @SuppressWarnings("unchecked") Map<String, Object> m = (Map<String, Object>) o;
            sb.append(m.get("backbone")).append(',').append('"').append(m.get("variant")).append('"').append(',')
              .append(m.get("protocol")).append(',').append(m.get("mean")).append(',')
              .append(m.get("std")).append(',').append(m.get("ci95")).append(',')
              .append(m.get("episodes")).append('\n');
        }
        Files.writeString(p, sb.toString(), StandardCharsets.UTF_8);
    }
}
