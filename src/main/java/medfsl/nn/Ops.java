package medfsl.nn;

import medfsl.tensor.Tensor;

/** 轻量算子集合：ReLU / 2x2 最大池化 / 全局平均池化 / 全连接。 */
public final class Ops {
    private Ops() {}

    public static final class ReLU {
        private Tensor x;
        public Tensor forward(Tensor inp) {
            this.x = inp;
            Tensor y = new Tensor(inp.N, inp.C, inp.H, inp.W);
            for (int i = 0; i < inp.d.length; i++) y.d[i] = inp.d[i] > 0 ? inp.d[i] : 0f;
            return y;
        }
        public Tensor backward(Tensor dy) {
            Tensor dx = new Tensor(x.N, x.C, x.H, x.W);
            for (int i = 0; i < dy.d.length; i++) dx.d[i] = x.d[i] > 0 ? dy.d[i] : 0f;
            return dx;
        }
    }

    /** 2x2 / stride 2 最大池化，记录 argmax 供反向散射。 */
    public static final class MaxPool2d {
        private int[] arg;
        private int N, C, H, W, OH, OW;
        private static final int K = 2, S = 2;

        public Tensor forward(Tensor inp) {
            N = inp.N; C = inp.C; H = inp.H; W = inp.W;
            OH = (H - K) / S + 1;
            OW = (W - K) / S + 1;
            Tensor y = new Tensor(N, C, OH, OW);
            arg = new int[N * C * OH * OW];
            for (int n = 0; n < N; n++)
                for (int c = 0; c < C; c++) {
                    int src = (n * C + c) * H * W;
                    int dst = (n * C + c) * OH * OW;
                    for (int oh = 0; oh < OH; oh++)
                        for (int ow = 0; ow < OW; ow++) {
                            float best = -Float.MAX_VALUE;
                            int bi = 0;
                            for (int kh = 0; kh < K; kh++)
                                for (int kw = 0; kw < K; kw++) {
                                    int idx = src + (oh * S + kh) * W + (ow * S + kw);
                                    float v = inp.d[idx];
                                    if (v > best) { best = v; bi = idx; }
                                }
                            y.d[dst + oh * OW + ow] = best;
                            arg[dst + oh * OW + ow] = bi;
                        }
                }
            return y;
        }

        public Tensor backward(Tensor dy) {
            Tensor dx = new Tensor(N, C, H, W);
            for (int n = 0; n < N; n++)
                for (int c = 0; c < C; c++) {
                    int dst = (n * C + c) * OH * OW;
                    for (int i = 0; i < OH * OW; i++) dx.d[arg[dst + i]] += dy.d[dst + i];
                }
            return dx;
        }
    }

    public static final class GlobalAvgPool {
        private int N, C, H, W, HW;
        public Tensor forward(Tensor inp) {
            N = inp.N; C = inp.C; H = inp.H; W = inp.W; HW = H * W;
            Tensor y = new Tensor(N, C, 1, 1);
            for (int n = 0; n < N; n++)
                for (int c = 0; c < C; c++) {
                    int off = (n * C + c) * HW;
                    double s = 0;
                    for (int i = 0; i < HW; i++) s += inp.d[off + i];
                    y.d[n * C + c] = (float) (s / HW);
                }
            return y;
        }
        public Tensor backward(Tensor dy) {
            Tensor dx = new Tensor(N, C, H, W);
            for (int n = 0; n < N; n++)
                for (int c = 0; c < C; c++) {
                    float g = dy.d[n * C + c] / HW;
                    int off = (n * C + c) * HW;
                    for (int i = 0; i < HW; i++) dx.d[off + i] = g;
                }
            return dx;
        }
    }

    public static final class Linear {
        public final Param w, b;
        private Tensor x;
        private int N, IN, OUT, C, H, W;

        public Linear(int in, int out, long seed, double initScale) {
            this.IN = in; this.OUT = out;
            this.w = new Param("fc_w", in * out);
            this.b = new Param("fc_b", out);
            java.util.Random r = new java.util.Random(seed);
            for (int i = 0; i < w.v.length; i++) w.v[i] = (float) ((r.nextDouble() * 2 - 1) * initScale);
        }

        public int inDim() { return IN; }
        public int outDim() { return OUT; }

        public Tensor forward(Tensor inp) {
            this.x = inp;
            this.N = inp.N; this.C = inp.C; this.H = inp.H; this.W = inp.W;
            int in = inp.C * inp.H * inp.W;
            if (in != IN) throw new IllegalStateException("linear in mismatch " + in + " vs " + IN);
            Tensor y = new Tensor(N, OUT, 1, 1);
            for (int n = 0; n < N; n++) {
                int off = n * IN;
                for (int o = 0; o < OUT; o++) {
                    float s = b.v[o];
                    int wb = o * IN;
                    for (int i = 0; i < IN; i++) s += w.v[wb + i] * x.d[off + i];
                    y.d[n * OUT + o] = s;
                }
            }
            return y;
        }

        public Tensor backward(Tensor dy) {
            Tensor dx = new Tensor(N, C, H, W);
            for (int n = 0; n < N; n++) {
                int off = n * IN;
                for (int o = 0; o < OUT; o++) {
                    float g = dy.d[n * OUT + o];
                    b.g[o] += g;
                    int wb = o * IN;
                    for (int i = 0; i < IN; i++) {
                        w.g[wb + i] += g * x.d[off + i];
                        dx.d[off + i] += w.v[wb + i] * g;
                    }
                }
            }
            return dx;
        }
    }
}
