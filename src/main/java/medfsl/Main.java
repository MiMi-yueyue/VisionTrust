package medfsl;

import medfsl.algo.Calibrator;
import medfsl.algo.FeatureBank;
import medfsl.data.Dataset;
import medfsl.exp.*;
import medfsl.nn.ResNet12;

import java.nio.file.Path;
import java.nio.file.Paths;

/** 命令行入口：java -cp out\classes medfsl.Main <cmd> */
public final class Main {

    public static final Path ROOT = Paths.get("").toAbsolutePath();
    public static final Path DATA = Paths.get(System.getProperty("fsl.data", ROOT.resolve("data/bloodmnist.npz").toString()));
    public static final Path RESULTS = ROOT.resolve("results");
    public static final Path MODELS = ROOT.resolve("models");

    public static final int[] WIDTHS = {16, 32, 64, 128};
    public static final int[] BLOCKS = {1, 2, 2, 2};

    public static void main(String[] args) throws Exception {
        String cmd = args.length > 0 ? args[0] : "help";
        switch (cmd) {
            case "smoke" -> smoke();
            case "run" -> new Runner(ROOT, DATA, RESULTS, MODELS).runAll();
            case "eval" -> {
                System.setProperty("fsl.evalonly", "true");
                new Runner(ROOT, DATA, RESULTS, MODELS).runAll();
            }
            case "serve" -> medfsl.web.WebServer.start(
                    args.length > 1 ? Integer.parseInt(args[1]) : 7788);
            case "report" -> new medfsl.report.ReportGenerator(ROOT, RESULTS, MODELS).build();
            case "export" -> new Runner(ROOT, DATA, RESULTS, MODELS).exportOnly();
            default -> {
                System.out.println("""
                        用法: java -cp out\\classes medfsl.Main <命令>
                          smoke    小规模端到端自检（数据加载 + 训练 20 episode + 评测）
                          run      完整实验矩阵（训练 + 评测 + 消融 + 结果落盘）
                          serve    启动医疗影像网页界面（默认 7788 端口）
                          report   由既有结果重新生成 HTML 报告
                          export   由已训练权重导出端侧量化模型
                        """);
            }
        }
    }

    static void smoke() throws Exception {
        System.out.println("[smoke] 加载数据: " + DATA);
        long t0 = System.currentTimeMillis();
        Setup s = Setup.load(DATA);
        System.out.println("[smoke] " + s.summary() + "  用时 " + (System.currentTimeMillis() - t0) + " ms");
        Dataset base = s.trainBase();
        Dataset val = s.valBase();
        System.out.println("[smoke] 基类训练集样本数 = " + base.n + "，类别数 = " + base.classes);

        ResNet12 net = new ResNet12(3, base.h, base.w, WIDTHS, BLOCKS, 8, 2024L);
        net.inMean = s.mean; net.inStd = s.std;
        System.out.println("[smoke] 参数量 = " + net.paramCount());

        Trainer.Cfg cfg = new Trainer.Cfg();
        cfg.episodes = 20;
        cfg.nWay = 5; cfg.kShot = 5; cfg.nQuery = 10;
        cfg.lambdaAlign = 0;
        cfg.logEvery = 5;
        t0 = System.currentTimeMillis();
        Trainer.trainProto(net, base, s.basePool, s.mean, s.std, cfg, val, System.out::println);
        System.out.println("[smoke] 训练 20 episode 用时 " + (System.currentTimeMillis() - t0) + " ms");

        net.setTrain(false);
        Dataset novel = s.testNovel();
        int[] all = new int[novel.n];
        for (int i = 0; i < novel.n; i++) all[i] = i;
        float[][] feat = FeatureBank.embed(net, novel, all, s.mean, s.std, 50);
        Bank bank = new Bank(feat, novel.y, novel.classes);
        Calibrator cal = new Calibrator(
                FeatureBank.embed(net, s.trainBase(), allIdx(s.trainBase().n), s.mean, s.std, 50), false);
        Evaluator.Result r = Evaluator.run(bank, s.novelPool, s.novelPool.length, 5, 15, 100, 7L, Variant.plain(), cal);
        System.out.printf("[smoke] 新类 3-way 5-shot 100ep 准确率 = %.4f ± %.4f%n", r.mean, r.ci95);
    }

    static int[] allIdx(int n) {
        int[] a = new int[n];
        for (int i = 0; i < n; i++) a[i] = i;
        return a;
    }
}
