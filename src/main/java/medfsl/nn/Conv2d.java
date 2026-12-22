package medfsl.nn;

import medfsl.tensor.Par;
import medfsl.tensor.Tensor;

/**
 * 3x3/1x1 卷积（NCHW）。前向 im2col + 对齐点积；反向重算 im2col 以节省内存。
 * 参数形状 [OC][IC][KH][KW]。
 */
public final class Conv2d {
    public final int IC, OC, KH, KW, SH, SW, PH, PW;
    public final Param w, b;

    private Tensor x;              // 输入引用（不修改）
    private int N, H, W, OH, OW, PN, P, K, OHW;

    public Conv2d(int ic, int oc, int k, int stride, int pad, long seed) {
        this(ic, oc, k, k, stride, stride, pad, pad, seed);
    }

    public Conv2d(int ic, int oc, int kh, int kw, int sh, int sw, int ph, int pw, long seed) {
        this.IC = ic; this.OC = oc; this.KH = kh; this.KW = kw;
        this.SH = sh; this.SW = sw; this.PH = ph; this.PW = pw;
        this.K = ic * kh * kw;
        this.w = new Param("conv_w", oc * K);
        this.b = new Param("conv_b", oc);
        bound(this.w, 1.0 / Math.sqrt(K), seed);
        bound(this.b, 1.0 / Math.sqrt(K), seed + 1);
    }

    private static void bound(Param p, double lim, long seed) {
        java.util.Random r = new java.util.Random(seed);
        for (int i = 0; i < p.v.length; i++) p.v[i] = (float) ((r.nextDouble() * 2 - 1) * lim);
    }

    public Tensor forward(Tensor inp) {
        this.x = inp;
        this.N = inp.N; this.H = inp.H; this.W = inp.W;
        this.OH = (H + 2 * PH - KH) / SH + 1;
        this.OW = (W + 2 * PW - KW) / SW + 1;
        this.P = OH * OW; this.PN = N * P; this.OHW = P;

        float[] col = new float[PN * K];
        im2col(col);

        Tensor y = new Tensor(N, OC, OH, OW);
        final float[] wv = w.v, bv = b.v, yv = y.d;
        final int P_ = P, K_ = K, OC_ = OC, PN_ = PN;
        Par.forRange(PN, (p0, p1) -> {
            for (int p = p0; p < p1; p++) {
                int n = p / P_, q = p - n * P_;
                int yBase = n * OC_ * P_ + q;
                int colBase = p * K_;
                for (int oc = 0; oc < OC_; oc++) {
                    float s = bv[oc];
                    int wb = oc * K_;
                    for (int k = 0; k < K_; k++) s += wv[wb + k] * col[colBase + k];
                    yv[yBase + oc * P_] = s;
                }
            }
        });
        return y;
    }

    private void im2col(float[] col) {
        float[] xd = x.d;
        for (int ic = 0; ic < IC; ic++)
            for (int kh = 0; kh < KH; kh++)
                for (int kw = 0; kw < KW; kw++) {
                    int k = (ic * KH + kh) * KW + kw;
                    for (int n = 0; n < N; n++) {
                        int xRow = (n * IC + ic) * H * W;
                        for (int oh = 0; oh < OH; oh++) {
                            int ih = oh * SH - PH + kh;
                            if (ih < 0 || ih >= H) continue;
                            int rowOff = xRow + ih * W;
                            for (int ow = 0; ow < OW; ow++) {
                                int iw = ow * SW - PW + kw;
                                if (iw < 0 || iw >= W) continue;
                                col[((n * P + oh * OW + ow)) * K + k] = xd[rowOff + iw];
                            }
                        }
                    }
                }
    }

    public Tensor backward(Tensor dy) {
        float[] col = new float[PN * K];
        im2col(col);

        final float[] dyv = dy.d, wv = w.v, dw = w.g, db = b.g;
        final int P_ = P, K_ = K, OC_ = OC, PN_ = PN;

        // dW / db：按位置分块 + 每线程私有缓冲，最后归约（大幅减少 col 的重复扫描）
        final int chunks = Math.max(1, Math.min(Par.THREADS, PN_ / 128));
        final float[][] bufs = new float[chunks][OC_ * K_];
        final float[][] bbufs = new float[chunks][OC_];
        Par.forRange(chunks, (c0, c1) -> {
            for (int ci = c0; ci < c1; ci++) {
                float[] dwl = bufs[ci], dbl = bbufs[ci];
                int from = (int) ((long) ci * PN_ / chunks);
                int to = (int) ((long) (ci + 1) * PN_ / chunks);
                for (int p = from; p < to; p++) {
                    int n = p / P_, q = p - n * P_;
                    int colBase = p * K_;
                    int dyBase = n * OC_ * P_ + q;
                    for (int oc = 0; oc < OC_; oc++) {
                        float g = dyv[dyBase + oc * P_];
                        dbl[oc] += g;
                        if (g == 0f) continue;
                        int wb = oc * K_;
                        for (int k = 0; k < K_; k++) dwl[wb + k] += g * col[colBase + k];
                    }
                }
            }
        });
        for (int ci = 0; ci < chunks; ci++) {
            float[] dwl = bufs[ci], dbl = bbufs[ci];
            if (dwl == null) continue;
            for (int i = 0; i < dwl.length; i++) dw[i] += dwl[i];
            for (int i = 0; i < dbl.length; i++) db[i] += dbl[i];
        }

        // dcol[p] = W^T * dy[p]
        float[] dcol = new float[PN * K];
        Par.forRange(PN, (p0, p1) -> {
            for (int p = p0; p < p1; p++) {
                int n = p / P_, q = p - n * P_;
                int colBase = p * K_;
                for (int oc = 0; oc < OC_; oc++) {
                    float g = dyv[n * OC_ * P_ + oc * P_ + q];
                    if (g == 0f) continue;
                    int wb = oc * K_;
                    for (int k = 0; k < K_; k++) dcol[colBase + k] += wv[wb + k] * g;
                }
            }
        });

        // col2im：按输入通道并行，避免同一像素多写竞争
        Tensor dx = new Tensor(N, IC, H, W);
        final float[] dxv = dx.d;
        final int H_ = H, W_ = W;
        Par.forRange(IC, (c0, c1) -> {
            for (int ic = c0; ic < c1; ic++)
                for (int kh = 0; kh < KH; kh++)
                    for (int kw = 0; kw < KW; kw++) {
                        int k = (ic * KH + kh) * KW + kw;
                        for (int n = 0; n < N; n++) {
                            int dRow = (n * IC + ic) * H_ * W_;
                            for (int oh = 0; oh < OH; oh++) {
                                int ih = oh * SH - PH + kh;
                                if (ih < 0 || ih >= H_) continue;
                                int rowOff = dRow + ih * W_;
                                for (int ow = 0; ow < OW; ow++) {
                                    int iw = ow * SW - PW + kw;
                                    if (iw < 0 || iw >= W_) continue;
                                    dxv[rowOff + iw] += dcol[((n * P + oh * OW + ow)) * K + k];
                                }
                            }
                        }
                    }
        });
        return dx;
    }
}
