package medfsl;

import medfsl.nn.*;
import medfsl.tensor.Tensor;

import java.util.Arrays;
import java.util.List;
import java.util.Random;

/**
 * 自检：卷积解析梯度校验（与小网络方向一致性校验）+ 前向吞吐基准。
 * 用法：java -cp out\classes medfsl.SelfTest [bench]
 */
public final class SelfTest {

    public static void main(String[] args) {
        boolean benchOnly = args.length > 0 && args[0].equals("bench");
        int fails = 0;
        if (!benchOnly) {
            fails += convExact();
            fails += netDirection();
        }
        if (fails == 0) System.out.println("[SelfTest] 梯度校验通过");
        else { System.out.println("[SelfTest] 失败项: " + fails); System.exit(1); }
        bench();
    }

    /** 纯卷积：与小网络解析梯度逐元素对齐（float32 下差分仍稳定）。 */
    static int convExact() {
        Random r = new Random(3);
        Tensor x = rand(3, 2, 7, 7, r);
        Conv2d c = new Conv2d(2, 4, 3, 1, 1, 5);
        Tensor y = c.forward(x);
        Tensor dy = rand(y.N, y.C, y.H, y.W, r);
        Arrays.fill(c.w.g, 0f);
        c.backward(dy);
        double worst = 0;
        for (int i = 0; i < c.w.size(); i++) {
            float o = c.w.v[i];
            c.w.v[i] = o + 1e-3f; double lp = dot(c.forward(x), dy);
            c.w.v[i] = o - 1e-3f; double lm = dot(c.forward(x), dy);
            c.w.v[i] = o;
            double num = (lp - lm) / 2e-3;
            worst = Math.max(worst, Math.abs(num - c.w.g[i]) / Math.max(1e-3, Math.abs(num) + Math.abs(c.w.g[i])));
        }
        boolean ok = worst < 1e-3;
        System.out.printf("[gradcheck] conv2d  maxRel=%.2e  %s%n", worst, ok ? "OK" : "FAIL");
        return ok ? 0 : 1;
    }

    /** 完整网络：用方向余弦判断反向传播链路是否正确（float32 差分幅度噪声较大）。 */
    static int netDirection() {
        Random r = new Random(11);
        ResNet12 net = new ResNet12(3, 28, 28, new int[]{8, 12, 16, 24}, new int[]{1, 2, 2, 2}, 5, 77L);
        net.setTrain(true);
        Tensor x = rand(4, 3, 28, 28, r);
        Tensor dl = rand(4, 5, 1, 1, r);
        net.zeroGrad();
        net.forward(x);
        net.backward(dl);

        double minCos = 1; String worstName = "";
        for (Param p : net.params()) {
            double norm = 0;
            for (float v : p.g) norm += (double) v * v;
            if (Math.sqrt(norm) < 1e-2) continue;
            double cos = cosine(p, q -> dot(net.forward(x), dl), 24, 1e-3);
            if (cos < minCos) { minCos = cos; worstName = p.name; }
        }
        boolean ok = minCos > 0.99;
        System.out.printf("[gradcheck] resnet12  minCos=%.4f (%s)  %s%n", minCos, worstName, ok ? "OK" : "FAIL");
        return ok ? 0 : 1;
    }

    static double cosine(Param p, Fn f, int samples, double eps) {
        int n = Math.min(samples, p.size());
        double[] num = new double[n], ana = new double[n];
        for (int s = 0; s < n; s++) {
            int i = (int) ((long) s * p.size() / n);
            float orig = p.v[i];
            ana[s] = p.g[i];
            p.v[i] = (float) (orig + eps); double lp = f.f(p);
            p.v[i] = (float) (orig - eps); double lm = f.f(p);
            p.v[i] = orig;
            num[s] = (lp - lm) / (2 * eps);
        }
        double d = 0, a = 0, b = 0;
        for (int i = 0; i < n; i++) { d += num[i] * ana[i]; a += num[i] * num[i]; b += ana[i] * ana[i]; }
        if (a == 0 || b == 0) return 1;
        return d / Math.sqrt(a * b);
    }

    interface Fn { double f(Param p); }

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

    static void bench() {
        int[][] ws = {{16, 32, 64, 128}, {16, 24, 40, 64}, {16, 32, 48, 64}};
        int[][] bs = {{1, 2, 2, 2}, {1, 1, 1, 1}, {1, 2, 2, 2}};
        int[] batches = {30, 60};
        for (int ci = 0; ci < ws.length; ci++)
            for (int batch : batches) {
                ResNet12 net = new ResNet12(3, 28, 28, ws[ci], bs[ci], 8, 99L);
                net.setTrain(true);
                Tensor x = rand(batch, 3, 28, 28, new Random(1));
                Tensor dy = new Tensor(batch, 8, 1, 1);
                for (int i = 0; i < dy.d.length; i++) dy.d[i] = 0.1f;
                net.forward(x); net.backward(dy);
                int iters = 4;
                long t0 = System.nanoTime();
                for (int i = 0; i < iters; i++) { net.zeroGrad(); net.forward(x); net.backward(dy); }
                double ms = (System.nanoTime() - t0) / 1e6 / iters;
                System.out.printf("[bench] w=%-18s b=%s batch=%2d params=%6d fwd+bwd=%6.1fms  %5.0f img/s%n",
                        Arrays.toString(ws[ci]), Arrays.toString(bs[ci]), batch, net.paramCount(), ms,
                        batch / (ms / 1000.0));
            }
    }
}
