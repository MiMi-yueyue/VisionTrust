package medfsl.exp;

import medfsl.algo.Calibrator;
import medfsl.algo.ProtoNet;
import medfsl.algo.ProtoRefiner;

import java.util.Random;

/** 在特征库上跑 episode 评测（支持校准 / 原型自适应更新开关）。 */
public final class Evaluator {

    public static final class Result {
        public String protocol = "";
        public String method = "";
        public int episodes;
        public double mean, std, ci95;
        public double driftRatio = 1.0;      // 任务尺度 / 基类尺度，越小说明特征被压缩
        public double[] perEpisode;
        public double[] perClassAcc;
    }

    public static Result run(Bank bank, int[] classPool, int nWay, int kShot, int nQuery,
                             int episodes, long seed, Variant v, Calibrator calib) {
        Random rnd = new Random(seed);
        Result r = new Result();
        r.episodes = episodes;
        r.method = v.name;
        r.perEpisode = new double[episodes];
        double[] perClassSum = new double[nWay];
        double[] perClassCnt = new double[nWay];
        double driftSum = 0;
        for (int i = 0; i < episodes; i++) {
            Bank.Ep e = Bank.sample(bank, classPool, nWay, kShot, nQuery, rnd);
            float[][] sup = bank.take(e.supIdx);
            float[][] qry = bank.take(e.qryIdx);
            if (v.calib && calib != null) {
                float[] tm = calib.taskMean(sup);
                float ts = calib.taskScale(sup);
                driftSum += ts / Math.max(1e-8f, calib.scaleBase);
                float[] tstd = v.perDim ? calib.taskStd(sup) : null;
                for (int k = 0; k < sup.length; k++)
                    sup[k] = v.perDim ? calib.applyPerDim(sup[k], tm, tstd, v.alpha, v.beta)
                            : calib.apply(sup[k], tm, ts, v.alpha, v.beta);
                for (int k = 0; k < qry.length; k++)
                    qry[k] = v.perDim ? calib.applyPerDim(qry[k], tm, tstd, v.alpha, v.beta)
                            : calib.apply(qry[k], tm, ts, v.alpha, v.beta);
            }
            float[][] p = v.pau
                    ? ProtoRefiner.refine(sup, nWay, kShot, qry, v.tau, v.pauIters, v.pauLambda)
                    : ProtoNet.prototypes(sup, nWay, kShot);
            float[][] lg = ProtoNet.logits(qry, p, v.tau);
            int[] pred = ProtoNet.predict(lg);
            double acc = 0;
            for (int q = 0; q < pred.length; q++) {
                boolean hit = pred[q] == e.qryLab[q];
                if (hit) acc += 1;
                perClassSum[e.qryLab[q]] += hit ? 1 : 0;
                perClassCnt[e.qryLab[q]] += 1;
            }
            r.perEpisode[i] = acc / pred.length;
        }
        r.perClassAcc = new double[nWay];
        for (int k = 0; k < nWay; k++) r.perClassAcc[k] = perClassCnt[k] > 0 ? perClassSum[k] / perClassCnt[k] : 0;
        double s = 0;
        for (double a : r.perEpisode) s += a;
        r.mean = s / episodes;
        double vv = 0;
        for (double a : r.perEpisode) vv += (a - r.mean) * (a - r.mean);
        r.std = Math.sqrt(vv / Math.max(1, episodes - 1));
        r.ci95 = 1.96 * r.std / Math.sqrt(episodes);
        r.driftRatio = v.calib ? driftSum / episodes : 1.0;
        return r;
    }
}
