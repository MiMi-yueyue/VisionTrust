package medfsl.exp;

import medfsl.algo.Episode;
import medfsl.algo.EpisodeSampler;
import medfsl.algo.FeatureBank;
import medfsl.algo.ProtoNet;
import medfsl.data.Dataset;
import medfsl.nn.Optim;
import medfsl.nn.Param;
import medfsl.nn.ResNet12;
import medfsl.tensor.Tensor;

import java.io.PrintStream;
import java.util.Random;
import java.util.function.Consumer;

/**
 * 情景式训练器。
 *
 * 训练目标： L = CE(原型分类) + λ · L_align
 * L_align 为基类特征分布的对角高斯负对数似然（均值-方差对齐正则项）：
 *   L_align = (1/(N·d)) Σ_i Σ_j ((z_ij - μ_bj) / σ_bj)²
 * 训练前期（前 alignStartFrac 比例）λ 取 0，用于先学到一个稳定的特征分布，
 * 之后再用统计量把它锚定在基类分布附近。
 */
public final class Trainer {

    public static final class Cfg {
        public int nWay = 5, kShot = 5, nQuery = 10;
        public int episodes = 200;
        public double lr = 1e-3, wd = 5e-4;
        public double lambdaAlign = 0.5;
        public double alignStartFrac = 0.6;
        public float tau = 10f;
        public long seed = 1L;
        public int logEvery = 10;
        public int alignStatSamples = 1200;
    }

    public static final class Stats {
        public double[] lossCurve = new double[0];
        public double[] valCurve;
        public int[] valAt;
        public float[] baseMean, baseStd;
        public double lambdaEffective;
    }

    public static Stats trainProto(ResNet12 net, Dataset base, int[] classPool, float[] mean, float[] std,
                                   Cfg cfg, Dataset val, Consumer<String> log) {
        net.setTrain(true);
        Optim opt = new Optim(Optim.Kind.ADAM, cfg.lr, 0.9, 0.999, 1e-8, cfg.wd, 0.9);
        EpisodeSampler sampler = new EpisodeSampler(base, classPool, cfg.seed);
        Random rnd = new Random(cfg.seed + 17);
        Random aug = new Random(cfg.seed + 99);

        float[] baseMean = null, baseStd = null;
        Stats st = new Stats();
        double[] losses = new double[cfg.episodes];
        java.util.List<Integer> valAt = new java.util.ArrayList<>();
        java.util.List<Double> valAcc = new java.util.ArrayList<>();

        int alignStart = (int) (cfg.episodes * cfg.alignStartFrac);
        for (int ep = 0; ep < cfg.episodes; ep++) {
            // 余弦学习率衰减
            double prog = (double) ep / Math.max(1, cfg.episodes - 1);
            double lrNow = cfg.lr * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * prog)));
            opt.setLr(lrNow);

            if (ep == alignStart && cfg.lambdaAlign > 0) {
                float[][] bf = sampleEmbeddings(net, base, mean, std, cfg.alignStatSamples, rnd);
                float[][] tmp = new float[1][];
                baseMean = new float[bf[0].length];
                baseStd = new float[bf[0].length];
                computeStats(bf, baseMean, baseStd);
                log.accept(String.format("  [align] 在第 %d 个 episode 启用分布对齐正则，统计量来自 %d 张基类图像", ep, bf.length));
            }

            Episode e = sampler.sample(cfg.nWay, cfg.kShot, cfg.nQuery);
            int[] idx = new int[e.supportSize() + e.querySize()];
            System.arraycopy(e.supportIdx, 0, idx, 0, e.supportSize());
            System.arraycopy(e.queryIdx, 0, idx, e.supportSize(), e.querySize());
            Tensor x = FeatureBank.batch(base, idx, mean, std, aug);
            Tensor feat = net.features(x);
            int d = net.featureDim();
            float[][] z = new float[idx.length][d];
            for (int i = 0; i < idx.length; i++) System.arraycopy(feat.d, i * d, z[i], 0, d);

            float[][] sup = slice(z, 0, e.supportSize());
            float[][] qry = slice(z, e.supportSize(), z.length);
            float[][] logitsQ = ProtoNet.logits(qry, ProtoNet.prototypes(sup, cfg.nWay, cfg.kShot), cfg.tau);
            float ce = ProtoNet.crossEntropy(logitsQ, e.queryLabel);

            float[][] gSup = ProtoNet.gradSupport(sup, qry, e.queryLabel, cfg.nWay, cfg.kShot, cfg.tau);
            float[][] gQry = ProtoNet.gradQuery(sup, qry, e.queryLabel, cfg.nWay, cfg.kShot, cfg.tau);

            double align = 0;
            if (baseMean != null && ep >= alignStart) {
                align = addAlignGrad(z, gSup, gQry, e.supportSize(), baseMean, baseStd, cfg.lambdaAlign);
            }

            Tensor dFeat = new Tensor(idx.length, d, 1, 1);
            for (int i = 0; i < e.supportSize(); i++) System.arraycopy(gSup[i], 0, dFeat.d, i * d, d);
            for (int i = 0; i < e.querySize(); i++)
                System.arraycopy(gQry[i], 0, dFeat.d, (e.supportSize() + i) * d, d);

            net.zeroGrad();
            net.backwardFromFeatures(dFeat);
            opt.step(net.params());

            losses[ep] = ce;
            if (ep % cfg.logEvery == 0 || ep == cfg.episodes - 1) {
                log.accept(String.format("  ep %3d/%d  CE=%.3f  align=%.3f  lr=%.2e", ep, cfg.episodes, ce, align, lrNow));
            }
            if (val != null && (ep % 50 == 49 || ep == cfg.episodes - 1)) {
                double a = quickVal(net, val, mean, std, cfg);
                valAt.add(ep);
                valAcc.add(a);
                log.accept(String.format("  [val] ep %d  acc=%.4f", ep, a));
            }
        }
        st.lossCurve = losses;
        st.baseMean = baseMean;
        st.baseStd = baseStd;
        st.valCurve = new double[valAcc.size()];
        st.valAt = new int[valAt.size()];
        for (int i = 0; i < valAcc.size(); i++) { st.valCurve[i] = valAcc.get(i); st.valAt[i] = valAt.get(i); }
        return st;
    }

    static void computeStats(float[][] f, float[] mean, float[] std) {
        int d = f[0].length, n = f.length;
        for (float[] z : f) for (int j = 0; j < d; j++) mean[j] += z[j];
        for (int j = 0; j < d; j++) mean[j] /= n;
        for (float[] z : f) for (int j = 0; j < d; j++) { float t = z[j] - mean[j]; std[j] += t * t; }
        for (int j = 0; j < d; j++) std[j] = (float) Math.sqrt(Math.max(std[j] / (n - 1), 1e-8));
    }

    static float addAlignGrad(float[][] z, float[][] gSup, float[][] gQry, int nSup,
                              float[] baseMean, float[] baseStd, double lambda) {
        int n = z.length, d = z[0].length;
        double loss = 0;
        double scale = 2.0 * lambda / (n * d);
        for (int i = 0; i < n; i++) {
            float[] g = i < nSup ? gSup[i] : gQry[i - nSup];
            for (int j = 0; j < d; j++) {
                double t = (z[i][j] - baseMean[j]) / baseStd[j];
                loss += t * t;
                g[j] += (float) (scale * (z[i][j] - baseMean[j]) / ((double) baseStd[j] * baseStd[j]));
            }
        }
        return (float) (loss / (n * d));
    }

    static float[][] sampleEmbeddings(ResNet12 net, Dataset ds, float[] mean, float[] std, int n, Random rnd) {
        int m = Math.min(n, ds.n);
        int[] pick = new int[m];
        for (int i = 0; i < m; i++) pick[i] = rnd.nextInt(ds.n);
        return FeatureBank.embed(net, ds, pick, mean, std, 50);
    }

    static float[][] slice(float[][] z, int from, int to) {
        float[][] out = new float[to - from][];
        for (int i = from; i < to; i++) out[i - from] = z[i];
        return out;
    }

    static double quickVal(ResNet12 net, Dataset val, float[] mean, float[] std, Cfg cfg) {
        int[] all = new int[val.n];
        for (int i = 0; i < val.n; i++) all[i] = i;
        float[][] f = FeatureBank.embed(net, val, all, mean, std, 50);
        int[] pool = new int[val.classes];
        for (int i = 0; i < val.classes; i++) pool[i] = i;
        EpisodeSampler s = new EpisodeSampler(val, pool, 999L);
        int nWay = Math.min(cfg.nWay, val.classes);
        double acc = 0;
        int eps = 20;
        for (int i = 0; i < eps; i++) {
            Episode e = s.sample(nWay, cfg.kShot, cfg.nQuery);
            float[][] sup = gather(f, e.supportIdx);
            float[][] qry = gather(f, e.queryIdx);
            float[][] lg = ProtoNet.logits(qry, ProtoNet.prototypes(sup, nWay, cfg.kShot), cfg.tau);
            acc += ProtoNet.accuracy(ProtoNet.predict(lg), e.queryLabel);
        }
        return acc / eps;
    }

    public static float[][] gather(float[][] f, int[] idx) {
        float[][] out = new float[idx.length][];
        for (int i = 0; i < idx.length; i++) out[i] = f[idx[i]];
        return out;
    }

    /**
     * 普通 ResNet12 基线：对基类做小批量监督分类（交叉熵）。
     * 只使用前 baseClasses 个 logit，相当于在基类上做 5 分类预训练。
     */
    public static Stats trainClassifier(ResNet12 net, Dataset base, float[] mean, float[] std,
                                        Cfg cfg, Dataset val, Consumer<String> log) {
        net.setTrain(true);
        int nC = base.classes;
        int batch = 48;
        int steps = cfg.episodes;
        Optim opt = new Optim(Optim.Kind.ADAM, cfg.lr, 0.9, 0.999, 1e-8, cfg.wd, 0.9);
        Random rnd = new Random(cfg.seed);
        Stats st = new Stats();
        double[] losses = new double[steps];
        java.util.List<Integer> valAt = new java.util.ArrayList<>();
        java.util.List<Double> valAcc = new java.util.ArrayList<>();
        for (int t = 0; t < steps; t++) {
            double prog = (double) t / Math.max(1, steps - 1);
            opt.setLr(cfg.lr * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * prog))));
            int[] idx = new int[batch];
            int[] lab = new int[batch];
            for (int i = 0; i < batch; i++) {
                idx[i] = rnd.nextInt(base.n);
                lab[i] = base.y[idx[i]];
            }
            Tensor x = FeatureBank.batch(base, idx, mean, std, rnd);
            Tensor logits = net.forward(x);
            float[][] a = new float[batch][nC];
            for (int i = 0; i < batch; i++)
                for (int k = 0; k < nC; k++) a[i][k] = logits.d[i * net.fc.outDim() + k];
            float loss = ProtoNet.crossEntropy(a, lab);
            float[][] p = ProtoNet.softmax(a);
            Tensor dl = new Tensor(batch, net.fc.outDim(), 1, 1);
            for (int i = 0; i < batch; i++)
                for (int k = 0; k < nC; k++)
                    dl.d[i * net.fc.outDim() + k] = (p[i][k] - (lab[i] == k ? 1f : 0f)) / batch;
            net.zeroGrad();
            net.backward(dl);
            opt.step(net.params());
            losses[t] = loss;
            if (t % cfg.logEvery == 0 || t == steps - 1)
                log.accept(String.format("  step %3d/%d  CE=%.3f", t, steps, loss));
            if (val != null && (t % 60 == 59 || t == steps - 1)) {
                net.setTrain(false);
                valAcc.add(quickVal(net, val, mean, std, cfg));
                valAt.add(t);
                net.setTrain(true);
                log.accept(String.format("  [val] step %d  acc=%.4f", t, valAcc.get(valAcc.size() - 1)));
            }
        }
        st.lossCurve = losses;
        st.valCurve = new double[valAcc.size()];
        st.valAt = new int[valAt.size()];
        for (int i = 0; i < valAcc.size(); i++) { st.valCurve[i] = valAcc.get(i); st.valAt[i] = valAt.get(i); }
        return st;
    }

    /**
     * FOMAML（一阶近似）：内循环在支撑集上用线性头做 2 步 SGD，
     * 外循环用查询集损失在「适配后参数」处的一阶梯度更新初始参数。
     */
    public static Stats trainFomaml(ResNet12 net, Dataset base, int[] classPool, float[] mean, float[] std,
                                    Cfg cfg, Dataset val, Consumer<String> log) {
        net.setTrain(true);
        Optim outer = new Optim(Optim.Kind.ADAM, cfg.lr, 0.9, 0.999, 1e-8, cfg.wd, 0.9);
        EpisodeSampler sampler = new EpisodeSampler(base, classPool, cfg.seed);
        int d = net.featureDim();
        Stats st = new Stats();
        double[] losses = new double[cfg.episodes];
        java.util.List<Param> ps = net.params();
        java.util.List<Integer> valAt = new java.util.ArrayList<>();
        java.util.List<Double> valAcc = new java.util.ArrayList<>();
        Random rnd2 = new Random(cfg.seed + 7);
        double innerLr = 0.02;
        int innerSteps = 2;

        for (int ep = 0; ep < cfg.episodes; ep++) {
            double prog = (double) ep / Math.max(1, cfg.episodes - 1);
            outer.setLr(cfg.lr * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * prog))));
            Episode e = sampler.sample(cfg.nWay, cfg.kShot, cfg.nQuery);
            Tensor xs = FeatureBank.batch(base, e.supportIdx, mean, std, rnd2);
            Tensor xq = FeatureBank.batch(base, e.queryIdx, mean, std, null);

            float[][] snap = new float[ps.size()][];
            for (int i = 0; i < ps.size(); i++) snap[i] = ps.get(i).v.clone();

            float[][] head = new float[cfg.nWay][d];
            float[] hb = new float[cfg.nWay];

            float lossQ = 0;
            for (int step = 0; step <= innerSteps; step++) {
                boolean outerStep = step == innerSteps;
                Tensor x = outerStep ? xq : xs;
                int[] lab = outerStep ? e.queryLabel : e.supportLabel;
                int n = lab.length;
                Tensor f = net.features(x);
                float[][] z = new float[n][d];
                for (int i = 0; i < n; i++) System.arraycopy(f.d, i * d, z[i], 0, d);
                float[][] a = new float[n][cfg.nWay];
                for (int i = 0; i < n; i++)
                    for (int k = 0; k < cfg.nWay; k++) {
                        float s = hb[k];
                        for (int j = 0; j < d; j++) s += head[k][j] * z[i][j];
                        a[i][k] = s;
                    }
                float loss = ProtoNet.crossEntropy(a, lab);
                float[][] p = ProtoNet.softmax(a);
                float[][] dLogit = new float[n][cfg.nWay];
                Tensor dFeat = new Tensor(n, d, 1, 1);
                for (int i = 0; i < n; i++)
                    for (int k = 0; k < cfg.nWay; k++) dLogit[i][k] = (p[i][k] - (lab[i] == k ? 1f : 0f)) / n;
                for (int i = 0; i < n; i++)
                    for (int j = 0; j < d; j++) {
                        float s = 0;
                        for (int k = 0; k < cfg.nWay; k++) s += dLogit[i][k] * head[k][j];
                        dFeat.d[i * d + j] = s;
                    }
                net.zeroGrad();
                net.backwardFromFeatures(dFeat);
                if (!outerStep) {
                    // 内循环：SGD 更新骨干与线性头
                    for (Param q : ps)
                        for (int i = 0; i < q.v.length; i++) q.v[i] -= (float) (innerLr * q.g[i]);
                    for (int k = 0; k < cfg.nWay; k++) {
                        for (int j = 0; j < d; j++) {
                            float gsum = 0;
                            for (int i = 0; i < n; i++) gsum += dLogit[i][k] * z[i][j];
                            head[k][j] -= (float) (innerLr * gsum);
                        }
                        float gb = 0;
                        for (int i = 0; i < n; i++) gb += dLogit[i][k];
                        hb[k] -= (float) (innerLr * gb);
                    }
                } else {
                    lossQ = loss;
                    // 恢复初始参数后按一阶元梯度更新
                    for (int i = 0; i < ps.size(); i++) System.arraycopy(snap[i], 0, ps.get(i).v, 0, snap[i].length);
                    outer.step(ps);
                }
            }
            losses[ep] = lossQ;
            if (ep % cfg.logEvery == 0 || ep == cfg.episodes - 1)
                log.accept(String.format("  ep %3d/%d  query CE=%.3f", ep, cfg.episodes, lossQ));
            if (val != null && (ep % 30 == 29 || ep == cfg.episodes - 1)) {
                net.setTrain(false);
                valAcc.add(quickVal(net, val, mean, std, cfg));
                valAt.add(ep);
                net.setTrain(true);
                log.accept(String.format("  [val] ep %d  acc=%.4f", ep, valAcc.get(valAcc.size() - 1)));
            }
        }
        st.lossCurve = losses;
        st.valCurve = new double[valAcc.size()];
        st.valAt = new int[valAt.size()];
        for (int i = 0; i < valAcc.size(); i++) { st.valCurve[i] = valAcc.get(i); st.valAt[i] = valAt.get(i); }
        return st;
    }
}

