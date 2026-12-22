package medfsl;

import medfsl.nn.*;
import medfsl.tensor.Tensor;

import java.util.Arrays;
import java.util.Random;

/** 分层梯度定位工具（开发期使用）。 */
public final class GradDebug {

    static double EPS = 1e-2;

    public static void main(String[] a) {
        Random r = new Random(3);

        // 1) 纯卷积
        Tensor x = rand(3, 2, 7, 7, r);
        Conv2d c = new Conv2d(2, 4, 3, 1, 1, 5);
        Tensor y = c.forward(x);
        Tensor dy = rand(y.N, y.C, y.H, y.W, r);
        Arrays.fill(c.w.g, 0f); Arrays.fill(c.b.g, 0f);
        c.backward(dy);
        System.out.printf("conv-only   w.rel=%.2e  b.rel=%.2e%n",
                worstRel(c.w, p -> dot(c.forward(x), dy)),
                worstRel(c.b, p -> dot(c.forward(x), dy)));

        // 2) 卷积 + BN（训练模式，批统计）
        BatchNorm bn = new BatchNorm(4);
        bn.train = true;
        Tensor y2 = bn.forward(c.forward(x));
        Tensor dy2 = rand(y2.N, y2.C, y2.H, y2.W, r);
        Arrays.fill(c.w.g, 0f); Arrays.fill(c.b.g, 0f);
        Arrays.fill(bn.gamma.g, 0f); Arrays.fill(bn.beta.g, 0f);
        Tensor d1 = bn.backward(dy2);
        c.backward(d1);
        System.out.printf("conv+bn     w.rel=%.2e  gamma.rel=%.2e  beta.rel=%.2e%n",
                worstRel(c.w, p -> dot(bn.forward(c.forward(x)), dy2)),
                worstRel(bn.gamma, p -> dot(bn.forward(c.forward(x)), dy2)),
                worstRel(bn.beta, p -> dot(bn.forward(c.forward(x)), dy2)));

        // 4) 单 stage、单 block、无池化：隔离残差块
        EPS = 1e-3;
        checkNet("1stage-1block", 1, 12, 12, new int[]{4}, new int[]{1}, 3, r);

        // 5) 两 stage：额外引入一次 maxpool
        checkNet("2stage-1block", 1, 12, 12, new int[]{4, 6}, new int[]{1, 1}, 3, r);

        // 6) 两 stage、每 stage 两个 block（同通道残差）
        checkNet("2stage-2block", 1, 12, 12, new int[]{4, 6}, new int[]{2, 2}, 3, r);

        // 7) 两 stage 但通道不变：只引入池化，不引入 1x1 捷径卷积
        checkNet("2stage-samech", 1, 12, 12, new int[]{4, 4}, new int[]{1, 1}, 3, r);

        // 8) 单 stage 两个 block：同通道残差，无池化
        checkNet("1stage-2block", 1, 12, 12, new int[]{4}, new int[]{2}, 3, r);

        // 9) 单 stage 单 block 但输出通道不同：只引入 1x1 捷径卷积
        checkNet("1stage-chg", 1, 12, 12, new int[]{4}, new int[]{1}, 3, r);
    }

    static void checkNet(String tag, int ch, int h, int w, int[] widths, int[] blocks, int classes, Random r) {
        ResNet12 net = new ResNet12(ch, h, w, widths, blocks, classes, 42L);
        net.setTrain(true);
        Tensor xi = rand(4, ch, h, w, r);
        Tensor dl = rand(4, classes, 1, 1, r);
        net.zeroGrad();
        net.forward(xi);
        net.backward(dl);
        double worst = 0; String who = "";
        for (Param p : net.params()) {
            double v = worstRel(p, q -> dot(net.forward(xi), dl));
            if (v > worst) { worst = v; who = p.name; }
        }
        double cs = 1; String who2 = "";
        for (Param p : net.params()) {
            double norm = 0;
            for (float v : p.g) norm += (double) v * v;
            if (Math.sqrt(norm) < 1e-2) continue;   // 梯度接近 0（如 BN 抵消掉卷积偏置）时方向无意义
            double v = cosine(p, q -> dot(net.forward(xi), dl));
            if (v < cs) { cs = v; who2 = p.name; }
        }
        System.out.printf("%-16s worstRel=%.2e (%s)  minCos=%.3f (%s)%n", tag, worst, who, cs, who2);

    }

    static Tensor rand(int n, int c, int h, int w, Random r) {
        Tensor t = new Tensor(n, c, h, w);
        for (int i = 0; i < t.d.length; i++) t.d[i] = (float) r.nextGaussian();
        return t;
    }

    static double dot(Tensor t, Tensor w) {
        double s = 0;
        for (int i = 0; i < t.d.length; i++) s += t.d[i] * w.d[i];
        return s;
    }

    interface Fn { double f(Param p); }

    /** 采样若干坐标，用余弦相似度判断梯度方向是否正确（对 float32 差分噪声更稳健）。 */
    static double cosine(Param p, Fn f) {
        int n = Math.min(60, p.size());
        double[] num = new double[n], ana = new double[n];
        for (int s = 0; s < n; s++) {
            int i = (int) ((long) s * p.size() / n);
            float orig = p.v[i];
            ana[s] = p.g[i];
            p.v[i] = (float) (orig + EPS);
            double lp = f.f(p);
            p.v[i] = (float) (orig - EPS);
            double lm = f.f(p);
            p.v[i] = orig;
            num[s] = (lp - lm) / (2 * EPS);
        }
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < n; i++) { dot += num[i] * ana[i]; na += num[i] * num[i]; nb += ana[i] * ana[i]; }
        if (na == 0 || nb == 0) return 1;
        return dot / Math.sqrt(na * nb);
    }

    static double worstRel(Param p, Fn f) {        double worst = 0;
        int stride = Math.max(1, p.size() / 4);
        for (int i = 0; i < p.size(); i += stride) {
            float orig = p.v[i];
            double an = p.g[i];
            p.v[i] = (float) (orig + EPS);
            double lp = f.f(p);
            p.v[i] = (float) (orig - EPS);
            double lm = f.f(p);
            p.v[i] = orig;
            double num = (lp - lm) / (2 * EPS);
            double rel = Math.abs(num - an) / Math.max(1e-3, Math.abs(num) + Math.abs(an));
            worst = Math.max(worst, rel);
        }
        return worst;
    }
}
