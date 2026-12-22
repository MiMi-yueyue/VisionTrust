package medfsl.nn;

import medfsl.tensor.Par;
import medfsl.tensor.Tensor;

/** BatchNorm2d：训练用批统计并更新滑动统计，推理用滑动统计。 */
public final class BatchNorm {
    public final Param gamma, beta;
    public final int C;
    public final float[] runMean, runVar;
    public boolean train = true;
    public float momentum = 0.1f, eps = 1e-5f;

    private Tensor x;
    private float[] mean, invStd;

    public BatchNorm(int c) {
        this.C = c;
        this.gamma = new Param("bn_g", c);
        this.beta = new Param("bn_b", c);
        java.util.Arrays.fill(gamma.v, 1f);
        this.runMean = new float[c];
        this.runVar = new float[c];
        java.util.Arrays.fill(runVar, 1f);
    }

    public Tensor forward(Tensor inp) {
        this.x = inp;
        this.mean = new float[C];
        this.invStd = new float[C];
        int N = inp.N, HW = inp.H * inp.W;
        int cnt = N * HW;
        Tensor y = new Tensor(N, C, inp.H, inp.W);
        final float[] xd = inp.d, yd = y.d, g = gamma.v, b = beta.v, mu = mean, is = invStd;
        final int C_ = C, HW_ = HW, N_ = N;
        Par.forRange(C, (c0, c1) -> {
            for (int c = c0; c < c1; c++) {
                float m, iv;
                if (train) {
                    double s = 0, s2 = 0;
                    for (int n = 0; n < N_; n++) {
                        int off = (n * C_ + c) * HW_;
                        for (int i = 0; i < HW_; i++) { float v = xd[off + i]; s += v; s2 += (double) v * v; }
                    }
                    m = (float) (s / cnt);
                    float var = (float) Math.max(s2 / cnt - (double) m * m, 0);
                    iv = (float) (1.0 / Math.sqrt(var + eps));
                    if (train) {
                        runMean[c] = (1 - momentum) * runMean[c] + momentum * m;
                        float unbiased = cnt > 1 ? var * cnt / (cnt - 1) : var;
                        runVar[c] = (1 - momentum) * runVar[c] + momentum * unbiased;
                    }
                } else {
                    // 推理：使用滑动统计量，与本批次的组成无关
                    m = runMean[c];
                    iv = (float) (1.0 / Math.sqrt(runVar[c] + eps));
                }
                mu[c] = m; is[c] = iv;
                for (int n = 0; n < N_; n++) {
                    int off = (n * C_ + c) * HW_;
                    for (int i = 0; i < HW_; i++) yd[off + i] = (xd[off + i] - m) * iv * g[c] + b[c];
                }
            }
        });
        return y;
    }

    public Tensor backward(Tensor dy) {
        Tensor dx = new Tensor(x.N, C, x.H, x.W);
        final float[] xd = x.d, dxv = dx.d, dyd = dy.d, g = gamma.v, dg = gamma.g, db = beta.g, mu = mean, is = invStd;
        final int C_ = C, HW_ = x.H * x.W, N_ = x.N;
        final int cnt = N_ * HW_;
        Par.forRange(C, (c0, c1) -> {
            for (int c = c0; c < c1; c++) {
                double sumDy = 0, sumDyX = 0;
                for (int n = 0; n < N_; n++) {
                    int off = (n * C_ + c) * HW_;
                    for (int i = 0; i < HW_; i++) {
                        float v = dyd[off + i];
                        sumDy += v;
                        sumDyX += v * (xd[off + i] - mu[c]) * is[c];
                    }
                }
                float mDy = (float) (sumDy / cnt), mDyX = (float) (sumDyX / cnt);
                float gsum = 0;
                for (int n = 0; n < N_; n++) {
                    int off = (n * C_ + c) * HW_;
                    for (int i = 0; i < HW_; i++) {
                        float xh = (xd[off + i] - mu[c]) * is[c];
                        float v = dyd[off + i];
                        dxv[off + i] = g[c] * is[c] * (v - mDy - xh * mDyX);
                        gsum += v * xh;
                    }
                }
                float gg = 0, bb = 0;
                for (int n = 0; n < N_; n++) {
                    int off = (n * C_ + c) * HW_;
                    for (int i = 0; i < HW_; i++) bb += dyd[off + i];
                }
                gg = gsum;
                synchronized (gamma) { dg[c] += gg; db[c] += bb; }
            }
        });
        return dx;
    }

    public Param[] params() { return new Param[]{gamma, beta}; }
}
